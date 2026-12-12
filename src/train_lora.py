"""LoRA fine-tuning of the 3B model on the training questions.

Colab:
    python src/train_lora.py --out /content/drive/MyDrive/sql-agent-results/lora/qwen2.5-coder-3b-sft
Check the training data on a Mac (no GPU):
    python src/train_lora.py --dry-run

The 113 train_reserve questions are the validation set for picking the best epoch.
"""
import argparse
import json
import math
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from prompts import build_messages  # noqa: E402

BASE = "Qwen/Qwen2.5-Coder-3B-Instruct"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
END = "<|im_end|>"  # Qwen's end-of-answer token: the model learns to stop after the SQL


def examples(questions_path, split):
    out = []
    for line in open(questions_path):
        q = json.loads(line)
        if q["split"] == split:
            out.append({"qid": q["qid"], "db": q["db"], "messages": build_messages(q),
                        "answer": "```sql\n" + q["gold_sql"].strip() + "\n```"})
    return out


def load_model(name, dtype):
    """Load the model on the GPU (works with old and new transformers versions)."""
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM
    key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    return AutoModelForCausalLM.from_pretrained(name, device_map={"": 0}, **{key: dtype})


def encode(tok, ex, max_len):
    prompt = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    end_id = tok.convert_tokens_to_ids(END)
    a = tok(ex["answer"], add_special_tokens=False)["input_ids"] + [end_id]
    if len(p) + len(a) > max_len:
        raise ValueError(f"{ex['qid']} is {len(p) + len(a)} tokens, more than --max-len {max_len}")
    return p + a, [-100] * len(p) + a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--questions", default=str(ROOT / "data" / "questions" / "questions.jsonl"))
    ap.add_argument("--out", default="/content/lora-adapter")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--accum", type=int, default=16, help="examples per weight update")
    ap.add_argument("--warmup", type=int, default=5, help="warmup updates")
    ap.add_argument("--max-len", type=int, default=3072)
    ap.add_argument("--seed", type=int, default=5937)
    ap.add_argument("--dry-run", action="store_true", help="only build and show the training data")
    args = ap.parse_args()

    train = examples(args.questions, "train")
    valid = examples(args.questions, "train_reserve")
    by_db = {db: sum(e["db"] == db for e in train) for db in sorted({e["db"] for e in train})}
    print(f"training examples: {len(train)} {by_db}; validation (reserve): {len(valid)}")
    if args.dry_run:
        ex = train[0]
        print("\n--- example prompt (user part, end) ---\n" + ex["messages"][1]["content"][-300:])
        print("--- example answer the model learns ---\n" + ex["answer"])
        print(f"\nlongest prompt+answer: {max(len(e['messages'][1]['content']) + len(e['answer']) for e in train):,} characters")
        return

    import numpy as np
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    if not torch.cuda.is_available():
        sys.exit("This needs a GPU (run it on Colab).")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gpu = torch.cuda.get_device_name(0)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16  # T4/V100: fp16
    print(f"GPU {gpu}, training precision {dtype}")

    tok = AutoTokenizer.from_pretrained(args.model)
    assert tok.convert_tokens_to_ids(END) != tok.unk_token_id
    train_enc = [encode(tok, e, args.max_len) for e in train]
    valid_enc = [encode(tok, e, args.max_len) for e in valid]
    print(f"tokens per example: max {max(len(i) for i, _ in train_enc)}, "
          f"answer tokens max {max(sum(x != -100 for x in lab) for _, lab in train_enc)}")

    model = load_model(args.model, dtype)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=args.dropout,
                                             target_modules=TARGETS, task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    for p in trainable:  # keep the small LoRA weights in full precision
        p.data = p.data.float()
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable LoRA weights: {n_train:,} of {n_all:,} ({100 * n_train / n_all:.2f}%)")

    updates_per_epoch = math.ceil(len(train_enc) / args.accum)
    total = updates_per_epoch * args.epochs
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, args.warmup, total)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    def loss_of(ids, labels):
        with torch.autocast("cuda", dtype=dtype):
            out = model(input_ids=torch.tensor([ids], device="cuda"), labels=torch.tensor([labels], device="cuda"))
        return out.loss.float()

    def valid_loss():
        model.eval()
        with torch.no_grad():
            total_loss = sum(loss_of(i, lab).item() for i, lab in valid_enc)
        model.train()
        return total_loss / len(valid_enc)

    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = {"settings": {k: v for k, v in vars(args).items() if k != "dry_run"}, "gpu": gpu, "precision": str(dtype),
           "train_examples": len(train_enc), "valid_examples": len(valid_enc), "trainable_weights": n_train,
           "updates": [], "epochs": []}
    v0 = valid_loss()
    log["epochs"].append({"epoch": 0, "valid_loss": v0})
    print(f"validation loss before training: {v0:.4f}")
    best, update, start = math.inf, 0, time.time()
    rng = random.Random(args.seed)
    model.train()
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(train_enc)))
        rng.shuffle(order)
        epoch_losses, window = [], []
        for k, idx in enumerate(order):
            loss = loss_of(*train_enc[idx])
            scaler.scale(loss / args.accum).backward()
            epoch_losses.append(loss.item())
            window.append(loss.item())
            if (k + 1) % args.accum == 0 or k + 1 == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                update += 1
                log["updates"].append({"update": update, "train_loss": sum(window) / len(window),
                                       "lr": sched.get_last_lr()[0]})
                if update % 5 == 0 or update == total:
                    print(f"  update {update}/{total}  train loss {sum(window) / len(window):.4f}  "
                          f"({time.time() - start:.0f}s)", flush=True)
                window = []
        v = valid_loss()
        kept = v < best
        log["epochs"].append({"epoch": epoch, "train_loss": sum(epoch_losses) / len(epoch_losses),
                              "valid_loss": v, "kept": kept})
        print(f"epoch {epoch}: train loss {sum(epoch_losses) / len(epoch_losses):.4f}, "
              f"validation loss {v:.4f}{'  <- best so far, saved' if kept else ''}", flush=True)
        if kept:
            best = v
            model.save_pretrained(out_dir)
            log["best_epoch"] = epoch
    if "best_epoch" not in log:
        sys.exit("Training failed: the validation loss was never a normal number (NaN). Nothing was saved.")
    log["minutes"] = round((time.time() - start) / 60, 1)
    json.dump(log, open(out_dir / "train_log.json", "w"), indent=1)  # written last: marks a finished run
    print(f"done in {log['minutes']} min; kept epoch {log['best_epoch']} (validation loss {best:.4f}) -> {out_dir}")


if __name__ == "__main__":
    main()
