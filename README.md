# LiRAC

**LLM-Guided Listwise Ranking with Adaptive Cutoffs**

Code and frozen-decision reproduction artifacts for the KSC paper **Spectral Clustering with LLM-Based Document Semantic Graphs** (거대언어모델 기반 문서 의미 그래프를 활용한 스펙트럴 군집화).

[Paper](docs/paper.pdf) · [한국어 안내](docs/README.ko.md) · [Method and protocol](docs/protocol.md) · [Artifact schema](docs/artifacts.md)
[Validation](docs/validation.md) · [Source trace](docs/source_trace.md)

## What is this research?

Embedding neighbors can share vocabulary while expressing different intentions or emotions. LiRAC asks an LLM to compare a document's neighbors under a natural-language clustering criterion, then converts the LLM's judgments into the graph consumed by spectral clustering.

For every document, LiRAC:

1. Retrieves its **20 nearest other documents** by squared Euclidean distance in the original embedding space.
2. Uses **one LLM response** to rank those candidates and identify an **adaptive cutoff**: the prefix judged to belong to the same category.
3. Converts ranks and the cutoff into continuous sigmoid edge weights.
4. Symmetrizes the graph and applies **spectral clustering with `cluster_qr`**.

The embedding model is frozen. Gold document labels are used only for evaluation, and the number of clusters **K is provided**. The LLM does not generate cluster labels or numerical edge weights.

![LiRAC pipeline](docs/overview.svg)

This repository preserves the **KSC experiment version**: `text-embedding-3-small`, `gpt-5-mini-2025-08-07` with reasoning effort `medium`, and the original F1/example prompt. The exact prompt is [here](prompts/ksc_joint_f1_example.txt); dataset criteria are in [prompts.py](src/lirac/prompts.py). Later prompt-C experiments, embedding refinement, and global reassignment studies are outside this release.

## Install

Use **Python 3.10** (the paper used 3.10.20). Python 3.11/3.12 are allowed by the package but the numerical reference is Python 3.10.

Download/clone this repository, change into its root directory, then:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows, activate with `.venv\Scripts\activate`. NumPy 1.26.4, SciPy 1.13.1, and scikit-learn 1.4.2 are pinned to the paper environment. The offline reproduction needs **no GPU, API key, raw text download, or model weights**. On an HPC system, install and run inside a compute allocation; [an optional Slurm example](examples/reproduce.sbatch) is provided.

## Quick start: recompute the paper results without API calls

```bash
# Rebuild LiRAC and embedding-only graphs, rerun spectral clustering, evaluate.
lirac reproduce --dataset bank77 --suite main --verify --output outputs/bank77

# All five datasets; ten spectral seeds per dataset and method.
lirac reproduce --dataset all --suite main --verify --output outputs/main
```

**This is not simply printing archived scores.** The command reads the original LLM rankings/cutoffs, constructs the sigmoid graph, fits spectral clustering again, and calculates ACC/NMI from the new assignments. The Spectral control reads the archived union-cosine graph. Reference scores are used only to check the independently computed scores.

The frozen artifacts are included in the package, so these commands also work outside the repository directory after installation. They contain numeric decisions, anonymous evaluation label IDs, and the baseline cosine graph; they do not contain document text, API credentials, or LLM reasoning traces.

Outputs:

- `dataset_results.csv`: dataset-level ACC, NMI, ARI and differences from reference scores, in percent.
- `macro_results.csv`: unweighted means over the requested datasets.
- `table.html`: methods as rows, dataset columns with separate ACC/NMI subcolumns.
- `per_seed.csv`, `selection_quality.csv`, `summary.json`: numerical runs, candidate-selection diagnostics, and execution metadata.
- Each method's graph, freshly computed assignments, and solver audit.

`--verify` exits with an error if ACC/NMI do not match the archived values within numerical tolerance. It never substitutes reference values. Different BLAS/platform builds can affect spectral eigensolvers; a mismatch is reported explicitly. For a faster diagnostic run use `--seeds 0` without `--verify`; this is not the paper's ten-seed aggregate.

## Reproduce the additional LiRAC experiments

```bash
# Table 2: full method, fixed cutoff, embedding ranking + fixed cutoff.
lirac reproduce --suite ablation --verify --output outputs/ablation

# Table 3: saved decisions from GPT-5-mini, Gemini, Qwen 9B and Qwen 35B.
lirac reproduce --suite models --verify --output outputs/models

# Figure 2: 0%, 10%, 30%, 50%, 100% random anchors.
# Five sampling seeds for partial budgets; ten spectral seeds per graph.
lirac reproduce --suite budget --verify --output outputs/budget

# All of the above, sharing duplicate conditions.
lirac reproduce --suite all --verify --output outputs/all
```

The budget experiment preserves baseline cosine weights on pairs with no selected-anchor observation. For observed pairs it uses the same zero-filled arithmetic symmetrization as full LiRAC. Consequently 0% is the Spectral baseline and 100% is exactly the full LiRAC graph. See [protocol](docs/protocol.md) for seeds, averaging, and the distinction between solver repeats and independent LLM generations.

This release executes LiRAC and the spectral control. The paper's k-means, Ward, Summaries as Centroids and LLMEdgeRefine rows remain comparison results in the PDF; their independent training/inference pipelines are not implemented by `reproduce`.

## Run LiRAC on your own documents

This route makes **paid API requests**. Running it again can yield different LLM judgments from the paper even with the same model name. Use the offline route above to reproduce the saved experiment.

### 1. Prepare texts and install the API dependency

Create a UTF-8 JSONL file with at least 21 documents, in a fixed row order:

```json
{"id": "d0", "text": "My card payment was declined."}
{"id": "d1", "text": "Why did my payment fail?"}
```

These two lines illustrate the format; they are not a complete 21-document input. An executable 24-document synthetic example is provided at [examples/documents.jsonl](examples/documents.jsonl). Additional fields such as `label` are ignored by preparation and inference. Use a separate label vector only when evaluating.

```bash
python -m pip install -e '.[api]'
# Set OPENAI_API_KEY in your shell/environment. Do not put it in source code.
```

### 2. Embed and retrieve candidates

```bash
lirac embed --documents examples/documents.jsonl \
  --output outputs/example/embeddings.npz

lirac prepare --documents examples/documents.jsonl \
  --embeddings outputs/example/embeddings.npz \
  --criterion "Group by the specific customer-support intent." \
  --output outputs/example/candidates.npz
```

If you already have embeddings, supply a `.npy` array of shape `(N, D)` in the **same document order** instead of running `embed`. No additional L2 normalization is applied. Each candidate set excludes the document itself, and candidates are shuffled using a label-free content hash. Paper candidate lists and their original shuffled order can be supplied with `prepare --frozen path/to/inputs.npz` when the corresponding original texts/embeddings are available.

Built-in paper criteria: `--dataset bank77`, `clinic`, `goemo`, `massive_D`, `massive_I`. Otherwise supply `--criterion`; the criterion describes the grouping perspective and should not enumerate gold classes.

### 3. Obtain ranking and cutoff

```bash
# Optional request preview; no API call.
lirac rank --documents examples/documents.jsonl \
  --candidates outputs/example/candidates.npz \
  --output outputs/example/llm --dry-run

# Actual API calls; first valid response per document is cached.
lirac rank --documents examples/documents.jsonl \
  --candidates outputs/example/candidates.npz \
  --output outputs/example/llm
```

The default is the archived GPT-5-mini model, `reasoning_effort=medium`, no temperature override, and the KSC retry policy: initial completion budget 4,000, up to 8,000 on truncation, two ordinary format-repair retries. **The historical KSC policy is different from later fixed-2,048 experiments.** `--retry-policy fixed2048` is an explicit alternative, not the paper configuration. The endpoint must support Chat Completions and the requested JSON schema/model settings.

The output includes `ranking_cutoff.npz` (all documents), per-document raw response/parsed decision/attempt records, original candidate input order, and a configuration fingerprint. Re-running with identical settings reuses valid responses. Changing the prompt/model/input requires a new output directory. Failed responses are recorded and are not silently accepted or repeatedly regenerated on resume.

### 4. Cluster

```bash
lirac cluster --rankings outputs/example/llm/ranking_cutoff.npz \
  --clusters 6 --output outputs/example/clustering
```

`--clusters` specifies the desired K. Output: `assignments.jsonl`, `clusters.npy`, `graph.npz`, and `result.json`. Cluster IDs are arbitrary. To evaluate, add `--labels path/to/labels.npy`; this vector is read **after** clustering and must follow the document row order.

## Results and interpretation

On the five KSC tasks, the reported average ACC/NMI are:

| Method | Mean ACC (%) | Mean NMI (%) |
|---|---:|---:|
| Spectral, union KNN20 cosine | 59.90 | 67.12 |
| LiRAC, GPT-5-mini | **66.51** | **73.56** |
| w/o cutoff | 65.17 | 71.83 |
| w/o cutoff & listwise ranking | 58.65 | 66.64 |

The improvement over the spectral control is **6.61 percentage points ACC** and **6.44 percentage points NMI**. The full per-dataset results and model comparison are in [the paper](docs/paper.pdf); `reproduce` creates new CSV/HTML tables.

LiRAC uses N logical ranking/cutoff requests at full coverage. Physical requests can exceed N because of retries. Spectral clustering considers the global graph, while the LLM sees only each document's local candidate list. Good candidate-selection metrics do not guarantee the best final clustering.

## Development

```bash
python -m pip install -e '.[dev]'
pytest -q
```

Tests cover sigmoid boundaries, missing reverse edges, partial-budget fallback, arbitrary cluster-label permutations, candidate validation, label exclusion from prompts, and API-cache reuse with a mocked client. CI performs only offline checks and never needs secrets.

## Paper and data attribution

Please cite **Spectral Clustering with LLM-Based Document Semantic Graphs** when using this implementation. The included PDF is the supplied KSC manuscript; author/venue bibliographic metadata should be filled from the final proceedings rather than guessed from the anonymous submission.

Dataset origins: BANKING77, CLINC150, GoEmotions, and MASSIVE (domain and intent views). The package contains the experiment's frozen numeric subset rather than redistributing their texts. Counts, original artifact checksums, and evaluation definitions are recorded in [the manifest](src/lirac/assets/ksc/manifest.json) and [artifact documentation](docs/artifacts.md).

No open-source license has been selected on the authors' behalf. The license decision should be made before public distribution; it does not affect local installation or the commands above.
