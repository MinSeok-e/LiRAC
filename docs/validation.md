# Release validation

Validated on 2026-12-03 with Python 3.10.20, NumPy 1.26.4, SciPy 1.13.1 and scikit-learn 1.4.2. All validation used CPU compute nodes and made **zero live LLM or embedding API calls**.

## Main experiment: independently installed environment

A fresh Python virtual environment was installed from `pyproject.toml`. The five datasets, LiRAC and Spectral, and all ten solver seeds were recomputed: **100 new spectral fits**. Every dataset's ACC and NMI matched the original full-precision results within 1e-8 percentage points (the largest discrepancy was numerical rounding, below 1e-12).

| Method | Mean ACC (%) | Mean NMI (%) |
|---|---:|---:|
| Spectral | 59.90 | 67.12 |
| LiRAC | 66.51 | 73.56 |

[New per-dataset results](results/main_dataset_results.csv) · [New macro results](results/main_macro_results.csv) · [Table](results/main_table.html)

The wheel was also built, installed into a separate directory, and executed from outside the source repository. Its bundled artifacts were sufficient to recompute BANK77 without access to the original experimental folders.

## Fidelity checks

- All **16,512** main-experiment initial request messages and JSON schemas matched the original requests exactly when reconstructed from the same texts and candidate orders.
- All **20** reconstructed LiRAC graphs (five datasets × four cached LLMs) matched the archived graph arrays exactly, including sparse structure and floating-point weights.
- Original candidate indices and displayed orders are preserved in the packaged artifacts. The original raw embedding arrays are not redistributed.
- Gold-label fields are excluded from prompts. Labels are read only for evaluation, never for inference or graph construction.

## Automated checks

**11 tests passed**, covering sigmoid boundary/tail weights, symmetry and missing reverse directions, partial-budget fallback, candidate validation, Hungarian label permutation invariance, neighbor retrieval ties, exclusion of label fields, ranking cache resume, truncation retry budgets, embedding-batch cache resume, and a complete mocked-inference-to-clustering pipeline.

The overview SVG parses correctly, and local Markdown links were checked. No live provider test was performed: API request construction, parsing, retry and cache behavior were tested with mocked responses. A fresh live run can differ from the saved paper decisions.

## Reproduce these checks

```bash
python -m pip install -e '.[dev]'
pytest -q
lirac reproduce --dataset all --suite main --verify --output outputs/main
```

Additional experiment suites are available as `ablation`, `models`, `budget`, and `all`. They use the same verified graph and clustering code with frozen decision files; `--verify` compares newly computed ACC/NMI against their archived references.

## All released experiment suites

All five datasets and all conditions (main, ablations, four cached LLMs, and random-anchor budgets) were checked with ten solver seeds per graph: **1,100 spectral fits** in the original numerical environment. Every ACC/NMI reference check passed. The main experiment was independently checked again in the fresh pip environment described above.

[Full dataset results](results/all_dataset_results.csv) · [Macro results](results/all_macro_results.csv) · [Full table](results/all_table.html) · [Machine-readable validation](results/validation.json)
