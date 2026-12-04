# Usage guide

[Back to README](../README.md) · [한국어 안내](README.ko.md) · [Experimental protocol](protocol.md)

## Environment

Use **Python 3.10** for the reference environment; the paper used 3.10.20. The package also permits Python 3.11 and 3.12. NumPy 1.26.4, SciPy 1.13.1, and scikit-learn 1.4.2 are pinned in `pyproject.toml`.

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, use `.venv\Scripts\activate`. On a Slurm system, perform installation and execution inside a compute allocation; an [example batch script](../examples/reproduce.sbatch) is provided.

Offline reproduction requires no GPU, API key, raw-text download, or model weights. The frozen artifacts are included in the installed package, so `lirac reproduce` also works outside the repository directory.

## Reproduce the paper

```bash
# Main comparison: LiRAC and the embedding-only spectral baseline.
lirac reproduce --dataset bank77 --suite main --verify --output outputs/bank77
lirac reproduce --dataset all --suite main --verify --output outputs/main

# Table 2: ranking and cutoff ablations.
lirac reproduce --suite ablation --verify --output outputs/ablation

# Table 3: saved decisions from four LLMs.
lirac reproduce --suite models --verify --output outputs/models

# Figure 2: 0%, 10%, 30%, 50%, and 100% random anchors.
lirac reproduce --suite budget --verify --output outputs/budget

# All suites, sharing duplicate conditions.
lirac reproduce --suite all --verify --output outputs/all
```

The commands reconstruct the graph from the original rankings and cutoffs, fit spectral clustering again, and calculate metrics from the new assignments. The spectral control uses the archived union-cosine graph. Reference scores are used only to verify the computed results.

Default evaluation uses ten spectral seeds per graph. Partial-anchor settings use five sampling seeds; solver repeats are averaged before sampling repeats, followed by an unweighted mean over datasets. The 0% budget reproduces the spectral baseline, and 100% reproduces the full LiRAC graph. See the [budget protocol](protocol.md#anchor-budgets-figure-2).

### Outputs

| Output | Contents |
|:---|:---|
| `dataset_results.csv` | Dataset-level ACC, NMI, ARI, and reference differences, in percent |
| `macro_results.csv` | Unweighted averages over the requested datasets |
| `table.html` | Methods as rows; datasets with separate ACC/NMI columns |
| `per_seed.csv` | Individual spectral runs |
| `selection_quality.csv` | Candidate-selection diagnostics |
| `summary.json` | Execution metadata |
| Per-method files | Reconstructed graphs, new assignments, and solver audits |

`--verify` exits with an error if ACC/NMI do not match the archived results within numerical tolerance. It never substitutes reference values. BLAS and platform differences can affect spectral eigensolvers; any mismatch is reported explicitly.

For a faster diagnostic run, use `--seeds 0` without `--verify`. This is not the paper's ten-seed aggregate.

## Run on your own documents

This path obtains new embeddings and LLM decisions through paid API calls. Fresh responses may differ from the paper's saved decisions, even with the same model name.

### 1. Prepare documents and API access

Create a UTF-8 JSONL file with **at least 21 documents**, keeping a fixed row order. Each line has an `id` and `text`:

```json
{"id": "d0", "text": "My card payment was declined."}
{"id": "d1", "text": "Why did my payment fail?"}
```

These two lines illustrate the format. For a runnable input, use the included [24-document synthetic example](../examples/documents.jsonl), which the commands below reference.

```bash
python -m pip install -e '.[api]'
# Set OPENAI_API_KEY in your shell/environment; do not put it in source code.
```

Additional document fields such as `label` are ignored by preparation and inference. Use a separate label vector only for evaluation.

### 2. Embed and retrieve candidates

```bash
lirac embed --documents examples/documents.jsonl \
  --output outputs/example/embeddings.npz

lirac prepare --documents examples/documents.jsonl \
  --embeddings outputs/example/embeddings.npz \
  --criterion "Group by the specific customer-support intent." \
  --output outputs/example/candidates.npz
```

If you already have embeddings, skip `embed` and pass a `.npy` array of shape `(N, D)` to `prepare`, in the **same document order**. No additional L2 normalization is applied. Retrieval uses squared Euclidean distance, excludes self, and shuffles the candidate list using a label-free content hash.

Use `--dataset bank77`, `clinic`, `goemo`, `massive_D`, or `massive_I` for a built-in paper criterion. Otherwise provide `--criterion` to describe the grouping perspective, without enumerating gold classes.

To preserve the paper's candidate lists and displayed order, `prepare --frozen path/to/inputs.npz` accepts the original frozen input file. This requires the corresponding original texts and embeddings in the correct row order; those texts and embedding arrays are not bundled.

### 3. Obtain rankings and cutoffs

```bash
# Preview one request without making an API call.
lirac rank --documents examples/documents.jsonl \
  --candidates outputs/example/candidates.npz \
  --output outputs/example/llm --dry-run

# Obtain and cache the first valid response for each document.
lirac rank --documents examples/documents.jsonl \
  --candidates outputs/example/candidates.npz \
  --output outputs/example/llm
```

The default model is `gpt-5-mini-2025-08-07`, with `reasoning_effort=medium` and no temperature override. The prompt is the original KSC F1/example prompt. The endpoint must support Chat Completions and the requested JSON schema and model settings.

The **historical KSC retry policy** starts with a 4,000-token completion budget, can increase up to 8,000 for truncation, and permits two ordinary format-repair retries. `--retry-policy fixed2048` is an explicit alternative; it does not reproduce the KSC request configuration. See the [protocol](protocol.md#prompt-and-llm) for details.

Saved outputs include:

- `ranking_cutoff.npz`: rankings and cutoffs for all documents.
- Per-document raw responses, parsed decisions, and attempt records.
- The candidate input order and a configuration fingerprint.

Rerunning identical settings reuses valid responses. A different prompt, model, or input requires a new output directory. Failed responses remain recorded and are not silently accepted or repeatedly regenerated on resume.

Full coverage requires N logical ranking/cutoff requests; retries can increase the physical request count.

### 4. Cluster and optionally evaluate

```bash
lirac cluster --rankings outputs/example/llm/ranking_cutoff.npz \
  --clusters 6 --output outputs/example/clustering
```

`--clusters` specifies K. The command saves `assignments.jsonl`, `clusters.npy`, `graph.npz`, and `result.json`. Cluster IDs are arbitrary.

For evaluation, add `--labels path/to/labels.npy`. The label vector must follow the document row order and is read **after clustering**, only to compute evaluation metrics.

## Development

```bash
python -m pip install -e '.[dev]'
ruff check src tests
ruff format --check src tests
pytest -q
```

Tests cover graph weights and symmetry, partial budgets, candidate validation, label exclusion, evaluation, and API-cache behavior using mocked responses. CI runs offline and needs no credentials. See [validation](validation.md) for the checks performed on this release.

The [code guide](code_guide.md) explains each module, the main arrays, and the path from a saved LLM decision to a graph and cluster assignment.
