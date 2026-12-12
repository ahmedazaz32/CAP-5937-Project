r"""Generate candidate SQL queries for each question.

vLLM on a GPU:
    python src/generate_candidates.py --backend vllm --model Qwen/Qwen2.5-Coder-3B-Instruct \
        --out results/candidates/qwen2.5-coder-3b.jsonl
32B model on OpenRouter (the key comes from an environment variable):
    OPENROUTER_API_KEY=$(cat ~/.openrouter_key) python src/generate_candidates.py --backend openai \
        --model qwen/qwen-2.5-coder-32b-instruct --base-url https://openrouter.ai/api/v1 \
        --api-key-env OPENROUTER_API_KEY --n 1 --temperature 0 --workers 8 \
        --splits train test_in_domain test_out_of_domain --out results/candidates/qwen2.5-coder-32b.jsonl

Results are saved after every chunk, so running it again continues where it stopped.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402
from prompts import build_messages  # noqa: E402

FENCED_SQL = re.compile(r"```(?:sql|sqlite)?\s*\n?(.*?)```", re.S | re.I)
BARE_SQL = re.compile(r"\b(WITH|SELECT)\b.*", re.S | re.I)


def extract_sql(text):
    """SQL from the first code block, or from the first SELECT/WITH. "" if there is none."""
    m = FENCED_SQL.search(text)
    if m:
        return m.group(1).strip()
    m = BARE_SQL.search(text)
    return m.group(0).strip() if m else ""


def load_questions(path, limit=None, splits=None):
    qs = [json.loads(line) for line in open(path)]
    if splits:
        qs = [q for q in qs if q["split"] in splits]
    return qs[:limit] if limit else qs


def done_qids(out):
    if not out.exists():
        return set()
    return {json.loads(line)["qid"] for line in open(out) if line.strip()}


def vllm_generator(args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len, seed=args.seed,
              gpu_memory_utilization=0.90, enable_prefix_caching=True,
              tensor_parallel_size=args.tensor_parallel)
    params = SamplingParams(n=args.n, temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_tokens, seed=args.seed)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_thinking else {}

    def generate(batch):
        outs = llm.chat([build_messages(q) for q in batch], params, use_tqdm=True, **extra)
        return [[{"text": c.text, "tokens": len(c.token_ids)} for c in o.outputs] for o in outs]
    return generate


def openai_generator(args):
    from openai import OpenAI
    key = os.environ[args.api_key_env].strip() if args.api_key_env else args.api_key
    client = OpenAI(base_url=args.base_url, api_key=key, max_retries=6, timeout=180)

    def one_question(q):
        cands = []
        for i in range(args.n):  # one request per candidate; not every server supports n > 1
            r = client.chat.completions.create(
                model=args.model, messages=build_messages(q), temperature=args.temperature,
                top_p=args.top_p, max_tokens=args.max_tokens, seed=args.seed + i)
            cands.append({"text": r.choices[0].message.content or "",
                          "tokens": r.usage.completion_tokens if r.usage else None,
                          "prompt_tokens": r.usage.prompt_tokens if r.usage else None})
        return cands

    def generate(batch):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:  # several questions at once
            return list(pool.map(one_question, batch))
    return generate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["vllm", "openai"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--questions", default=str(ROOT / "data" / "questions" / "questions.jsonl"))
    p.add_argument("--splits", nargs="*", help="only these splits (default: all questions)")
    p.add_argument("--limit", type=int)
    p.add_argument("--n", type=int, default=5, help="candidates per question")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--seed", type=int, default=5937)
    p.add_argument("--chunk", type=int, default=200, help="questions per saved chunk")
    p.add_argument("--dtype", default="auto", help="vllm: use 'half' on V100 GPUs")
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--tensor-parallel", type=int, default=1)
    p.add_argument("--no-thinking", action="store_true", help="vllm: turn off 'thinking' in Qwen3-style models")
    p.add_argument("--base-url", default="http://localhost:11434/v1")
    p.add_argument("--api-key", default="none", help="only for local servers; use --api-key-env for real keys")
    p.add_argument("--api-key-env", help="read the API key from this environment variable")
    p.add_argument("--workers", type=int, default=1, help="openai backend: questions sent at the same time")
    args = p.parse_args()

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    questions = load_questions(args.questions, args.limit, args.splits)
    finished = done_qids(out)
    todo = [q for q in questions if q["qid"] not in finished]
    print(f"{len(questions)} questions, {len(finished)} already done, {len(todo)} to go")
    if not todo:
        return
    generate = vllm_generator(args) if args.backend == "vllm" else openai_generator(args)
    settings = {k: getattr(args, k) for k in ("backend", "model", "n", "temperature", "top_p", "max_tokens", "seed")}
    start = time.time()
    for i in range(0, len(todo), args.chunk):
        batch = todo[i:i + args.chunk]
        t0 = time.time()
        results = generate(batch)
        seconds = round((time.time() - t0) / len(batch), 3)
        with out.open("a") as f:
            for q, cands in zip(batch, results):
                f.write(json.dumps({
                    "qid": q["qid"], "db": q["db"], "split": q["split"], **settings,
                    "seconds_per_question": seconds,
                    "candidates": [{**c, "sql": extract_sql(c["text"])} for c in cands],
                }) + "\n")
        print(f"saved {min(i + args.chunk, len(todo))}/{len(todo)}  ({time.time() - start:.0f}s so far)", flush=True)


if __name__ == "__main__":
    main()
