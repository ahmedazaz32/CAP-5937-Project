# Self-Correcting SQL Data-Analyst Agent

Final project for CAP 5937 Applied Machine Learning (Fall 2026).

People who don't know SQL still want answers from databases, for example
*"Which airline had the highest average departure delay out of Orlando (MCO) in 2025?"*.
A language model can turn the question into SQL and run it. Big models are good at this.
Small models that can run on a laptop make mistakes: some queries crash, and some run fine
but return the wrong answer.

This project gives a small model a way to check its own work:

1. Qwen2.5-Coder-3B writes 5 SQL queries for the question.
2. Every query is run on the database (read-only, 5 second limit).
3. A trained verifier scores each query and the agent picks the highest score.
4. If even the best score is low, the agent asks a bigger model (Qwen2.5-Coder-32B) instead.

The verifier is the machine learning part. It is a classic model (logistic regression,
random forest, XGBoost, LightGBM or a small neural network) trained on 54 features of each
query. The training labels come for free: every query is run and its result is compared
with the result of the correct query.

## Data

Three SQLite databases built from public data that was not prepared for machine learning:

| Database | Used for | Source | Contents |
|---|---|---|---|
| `flights` | training and in-domain test | U.S. Bureau of Transportation Statistics, Reporting Carrier On-Time Performance (2025) | 1,230,120 domestic flights to or from Florida airports, 13 airlines, 162 airports |
| `nba` | training and in-domain test | stats.nba.com through the [`nba_api`](https://github.com/swar/nba_api) package | 3,941 games (2023-24 to 2025-26), 802 players, team and player box scores |
| `movies` | out-of-domain test only | [IMDb non-commercial datasets](https://datasets.imdbws.com), downloaded 2026-12-07 | 12,743 feature films with at least 10,000 votes, 90,746 people, 243,595 credits |

Nothing is trained or tuned on the movies database. It checks whether the verifier still
works on a database it has never seen.

Some checks against published numbers: NBA win totals match the 2024-25 standings
(Thunder 68-14, Cavaliers 64-18, Magic 41-41), and *The Shawshank Redemption* is rated 9.3
with Tim Robbins, Morgan Freeman and Bob Gunton as the top billed cast.

IMDb data is for personal and non-commercial use. Information courtesy of IMDb
(https://www.imdb.com). Used with permission.

### Questions

There are 74 question patterns (28 flights, 27 NBA, 19 movies). Each pattern has a few
wordings with blanks and the correct SQL. `generate_questions.py` fills the blanks with real
values from the database, runs the correct SQL and keeps the question only if the answer
is clean (no NULLs, no zero counts, no ties when the question asks for a single top item).
Every pattern's correct SQL was also checked against a second query written separately.

| Set | Questions | Notes |
|---|---|---|
| `train` | 400 | flights 200, NBA 200, from 39 patterns |
| `train_reserve` | 113 | extra training questions, only used as validation for LoRA |
| `test_in_domain` | 450 | flights 253, NBA 197. 200 use training patterns with new values, 250 come from 16 patterns never used in training |
| `test_out_of_domain` | 350 | movies, 19 patterns |
| `test_unused`, `dropped` | 61, 2 | cut to get round test sizes, and 2 ambiguous questions |

The questions are in `data/questions/questions.jsonl` (spreadsheet copy in
`data/questions/questions.xlsx`).

A query counts as right when its result matches the correct result. Row order only matters
when the question asks for a ranking, extra columns are allowed, numbers are compared at the
precision the question asks for, and a name split into first and last name columns also counts.

## Results

Accuracy = share of questions where the chosen query gives the right answer.

| Method | In-domain test (450) | Movies test (350) |
|---|---|---|
| First attempt | 36.4% | 51.1% |
| Majority vote | 57.3% | 56.3% |
| XGBoost verifier | 65.3% | 69.1% |
| Best possible pick | 73.1% | 72.9% |
| 32B model alone | 81.6% | 81.7% |
| Agent (3B + verifier, 32B when unsure) | 82.7% | 83.7% |

- All five verifiers beat majority vote and first attempt (McNemar test, Holm corrected).
- The agent matches the 32B model while sending it only 44% (in-domain) and 49% (movies) of the questions.
- LoRA fine-tuning of the 3B model helped a lot on flights and NBA but hurt badly on movies
  (69.1% down to 30.6% with the verifier).

Figures are in `results/figures/`.

## Code

```
src/
  build_flights.py, download_nba.py, build_nba.py, build_movies.py   build the databases
  common.py                 schema text, read-only query runner, result matching
  tmpl_base.py, templates_*.py, generate_questions.py   question patterns and question generation
  check_gold.py             check the correct answers with second queries
  export_questions_xlsx.py  spreadsheet copy of the questions
  prompts.py                the prompt the model gets
  generate_candidates.py    candidate queries (vLLM on Colab, or OpenRouter)
  label_candidates.py       run every candidate and mark it right or wrong
  features.py               54 features per candidate
  train_verifiers.py        baselines and 5-fold CV for the verifiers
  cv_analysis.py            McNemar, feature ablation and importance on training data
  fit_final_verifiers.py    train the final verifiers on all training questions
  final_test.py             the one-time test on both test sets
  self_correction.py        escalation to the 32B model
  train_lora.py, merge_lora.py, compare_lora.py   LoRA fine-tuning experiment
  strict_check.py, hyperparameter_table.py, make_figures.py   extra checks, table, figures
notebooks/
  colab_generate_candidates.ipynb   candidate generation on a Colab GPU
  colab_lora_sft.ipynb              LoRA training and generation on a Colab GPU
results/                    candidates, labels, features, models, test results and figures
```

## Running it

Setup:

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

The raw downloads (about 1.8 GB) and the databases (about 220 MB) are not in the repo.
To rebuild them:

```bash
# flights: 12 monthly files for 2025 plus two lookup tables
mkdir -p data/raw/bts data/raw/bts_lookup
for m in $(seq 1 12); do
  curl -sSL -o "data/raw/bts/ontime_2025_$(printf %02d $m).zip" \
    "https://transtats.bts.gov/PREZIP/On_Time_Reporting_Carrier_On_Time_Performance_1987_present_2025_${m}.zip"
done
curl -sSL -o data/raw/bts_lookup/L_UNIQUE_CARRIERS.csv "https://www.transtats.bts.gov/Download_Lookup.asp?Y11x72=Y_haVdhR_PNeeVRef"
curl -sSL -o data/raw/bts_lookup/L_AIRPORT.csv "https://www.transtats.bts.gov/Download_Lookup.asp?Y11x72=Y_NVecbeg"
.venv/bin/python src/build_flights.py data/raw/bts data/raw/bts_lookup data/db/flights.db

# NBA
.venv/bin/python src/download_nba.py data/raw/nba
.venv/bin/python src/build_nba.py data/raw/nba data/db/nba.db

# movies
mkdir -p data/raw/imdb
for f in title.basics title.ratings title.crew title.principals name.basics; do
  curl -sSL -o "data/raw/imdb/$f.tsv.gz" "https://datasets.imdbws.com/$f.tsv.gz"
done
.venv/bin/python src/build_movies.py data/raw/imdb data/db/movies.db
```

IMDb updates its files every day, so a movies database rebuilt later will have slightly
different ratings and vote counts. The experiments used the 2026-12-07 download.

Main pipeline (`python` = `.venv/bin/python`):

```bash
python src/generate_questions.py data/questions/questions.jsonl
python src/prompts.py
# candidates: run notebooks/colab_generate_candidates.ipynb on Colab, copy the output to results/candidates/
python src/label_candidates.py results/candidates/qwen2.5-coder-3b.jsonl results/labels/qwen2.5-coder-3b.jsonl
python src/features.py results/labels/qwen2.5-coder-3b.jsonl results/features/qwen2.5-coder-3b.csv
python src/train_verifiers.py results/features/qwen2.5-coder-3b.csv results/verifier
python src/cv_analysis.py results/features/qwen2.5-coder-3b.csv results/verifier
python src/fit_final_verifiers.py results/features/qwen2.5-coder-3b.csv results/verifier
python src/final_test.py results/features/qwen2.5-coder-3b.csv results/verifier/final_models results/final_test
```

Self-correction with the 32B model (needs an OpenRouter key in an environment variable,
see the docstring of `generate_candidates.py`), then:

```bash
python src/label_candidates.py results/candidates/qwen2.5-coder-32b.jsonl results/labels/qwen2.5-coder-32b.jsonl
python src/self_correction.py results/self_correction
```

LoRA: run `notebooks/colab_lora_sft.ipynb` on Colab, copy the candidates to
`results/candidates/qwen2.5-coder-3b-sft.jsonl`, then label them, build features, and run:

```bash
python src/final_test.py results/features/qwen2.5-coder-3b-sft.csv results/verifier/final_models results/final_test_sft --train-features results/features/qwen2.5-coder-3b.csv
python src/compare_lora.py results/final_test results/final_test_sft results/lora_comparison
```

Figures and the hyperparameter table:

```bash
python src/strict_check.py results/final_test
python src/hyperparameter_table.py
python src/make_figures.py results/figures
```

## Related work

- A. Ni et al., "LEVER: Learning to Verify Language-to-Code Generation with Execution," ICML 2023.
- X. Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models," ICLR 2023 (majority vote baseline).
