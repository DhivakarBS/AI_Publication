# Reference Integrity Evaluation Harness (`/eval`)

Standalone, **stdlib-only** slice-stratified evaluation harness (`csv`, `json`, `argparse`, `time`, `pathlib`, `random`) — zero `pandas`, zero `pytest`, and zero modifications to files outside `eval/`.

## Benchmark Slices (`eval/ground_truth.json`)
- **`real_clean`** (`label: "REAL"`): real papers sampled from `papers.csv` (or a folder of `.pdf`/`.txt` manuscripts).
- **`real_hard`** (`label: "REAL"`): reproducible hard-to-index structural edge cases (DOI-less arXiv/preprint entries, URL-only web/documentation links, living encyclopedia/wiki entries, initials-only author lists, and DOI-less book/workshop entries).
- **`fake`** (`label: "FAKE"`): fabricated titles/authors and real titles paired with non-existent DOIs.
- **`mismatched`** (`label: "MISMATCHED"`): real DOIs paired with altered titles, years, or authors.
- **`retracted`** (`label: "RETRACTED"`): loaded from optional `--retraction-csv` (0 entries with valid schema if omitted).

## 1. Build the Enlarged Ground-Truth Testset

```powershell
# Default --n 50 real_clean papers (seed=42)
C:\Users\ELCOT\AppData\Local\Programs\Python\Python312\python.exe eval\build_testset.py `
  --input gpt_explore\dataset\metadata\papers.csv `
  --n 50 `
  --seed 42 `
  --output eval\ground_truth.json
```

Include real retracted entries from a local Retraction Watch CSV:

```powershell
C:\Users\ELCOT\AppData\Local\Programs\Python\Python312\python.exe eval\build_testset.py `
  --input gpt_explore\dataset\metadata\papers.csv `
  --retraction-csv path\to\retraction_watch.csv `
  --n 50 `
  --seed 42
```

## 2. Run Evaluation

```powershell
# System B only: Deterministic Reference Integrity checker (0 Gemini calls)
C:\Users\ELCOT\AppData\Local\Programs\Python\Python312\python.exe eval\run_eval.py

# Include System A (Plain Gemini x3 baseline) and System C (Deterministic + Gemini summary)
C:\Users\ELCOT\AppData\Local\Programs\Python\Python312\python.exe eval\run_eval.py --with-gemini-baseline
```

## Outputs
- `eval/ground_truth.json` — seeded entries with `label`, `slice`, and `slice_counts`
- `eval/results.csv` — measured Precision / Recall / F1 per category (`FAKE`, `MISMATCHED`, `RETRACTED`), `fpr_real_clean`, `fpr_real_hard`, `unverified_rate_real_hard`, `consistency_3run`, `runtime_sec`, and `gemini_calls`
- Markdown summary table printed to stdout (`N/A` when a category has 0 support)
