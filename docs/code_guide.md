# Reading and extending the code

LiRAC has two execution paths. Both use the same graph construction and spectral clustering functions.

```text
Saved paper decisions ── reproduce ── graph ── spectral clustering ── evaluation

Your documents ── embed ── prepare ── rank ── cluster ── optional evaluation
```

Only `embed` and uncached `rank` requests need an API. Gold labels never enter retrieval, prompts, graph construction, or cluster assignment.

## Where to start

| File | Responsibility | Functions to read first |
|:---|:---|:---|
| [cli.py](../src/lirac/cli.py) | Arguments and command dispatch | `build_parser`, `main` |
| [core.py](../src/lirac/core.py) | Retrieval, edge weights, symmetry, clustering, metrics | `nearest_candidates`, `directed_scores`, `build_graph`, `spectral_cluster` |
| [prompts.py](../src/lirac/prompts.py) | KSC prompt, candidate order, JSON schema, response validation | `messages`, `parse_response` |
| [pipeline.py](../src/lirac/pipeline.py) | Fresh-data embedding and ranking workflow | `embed`, `prepare`, `rank`, `request_one` |
| [clustering.py](../src/lirac/clustering.py) | Cluster a saved decision file and export assignments | `cluster` |
| [reproduce.py](../src/lirac/reproduce.py) | Offline experiment suites and result tables | `reproduce`, `_scenario_graph`, `_evaluate_graph` |
| [io.py](../src/lirac/io.py) | JSON/NPZ, fingerprints, and document reading | `read_documents`, `write_json`, `write_npz` |

To understand the method itself, start with **`core.py`**. To reproduce the paper, follow **`reproduce.py` → `core.py`**. To inspect the LLM requests, follow **`pipeline.py` → `prompts.py`**.

## Arrays and identifiers

Let N be the document count, D the embedding dimension, and M the candidate count (20 in the KSC pipeline).

| Value | Shape / type | Meaning |
|:---|:---|:---|
| `embeddings` | N × D floats | Fixed document representations; no additional normalization before retrieval |
| `candidates` | N × M integers | Document row indices, ordered by embedding distance |
| `input_order` | N × M integers | The same candidates in the order presented to the LLM |
| `rankings` | N × M integers | The same candidates in the LLM's predicted order |
| `cutoffs` | N integers | Number of candidates within the predicted same-category boundary |
| `doc_ids` | N strings | External identifiers; distinct from numerical row indices |
| `graph` | N × N float64 CSR | Sparse, symmetric, nonnegative affinity with a zero diagonal |
| `predicted` | N integers | Arbitrary cluster IDs |

Candidate IDs such as `C001` identify **positions in `input_order`**, not corpus row numbers or predicted ranks. `parse_response` maps them back to document row indices and rejects missing, duplicate, or unknown IDs.

## From ranking to graph

For rank r starting at 1 and cutoff c, the directed score is:

```text
score = sigmoid((c + 0.5 - r) / 0.5)
```

For four candidates and cutoff 2, the scores are approximately **0.953, 0.731, 0.269, 0.047**. The cutoff is a weighting boundary; candidates beyond it retain small positive weights.

`directed_scores` creates A. `symmetrize` computes **W = (A + A.T) / 2**. If only one direction exists, the resulting undirected weight is half that direction's score. `spectral_cluster` uses the fixed KSC settings: precomputed affinity, ARPACK, K eigenvectors, and `cluster_qr` assignment.

In partial-anchor experiments, `build_graph` keeps the baseline cosine weight only when **neither direction was observed**. A pair touched by an observed anchor uses the LiRAC weight. This is why the 100% condition reduces to ordinary LiRAC.

## Inference and caching

`prepare` saves candidate indices, shuffled input order, and input fingerprints. `rank` then:

1. Checks that the documents and candidate file match the saved configuration.
2. Constructs each prompt when its worker needs it.
3. Reuses a valid cached decision, or makes a request under the selected retry policy.
4. Saves the response and attempt history before collecting the full ranking/cutoff arrays.

At most twice the worker count is queued in one window. A complete valid response cache can be reused without initializing an API client. Failed or corrupt cache entries stop the run for inspection; they do not silently trigger fresh paid requests.

JSON and compressed NPZ files written through `io.py` are replaced atomically after a successful write. An interrupted write does not replace an existing completed file. This protects individual cache files, not an entire multi-file experiment transaction. Use separate output directories for separate jobs.

## What was optimized

- **Neighbor selection:** select the closest M distances before sorting them, instead of sorting all N distances for each document. Boundary ties retain the original stable row-index order. Retrieval still computes exact pairwise distances in batches.
- **Sigmoid scores:** compute the small table of all cutoff/rank combinations once per graph. Reusing the original scalar formula preserves floating-point values exactly.
- **Prompt preparation:** construct prompts on demand instead of storing every request at once. A dry run constructs just its single example request.
- **Experiment replay:** reuse each loaded decision file across related conditions and separate graph building, evaluation, and aggregation.

These changes reduce overhead without changing the KSC prompt or numerical protocol. See [validation](validation.md) for measured checks and their scope.

## Making a research change

Change one layer at a time: prompts in `prompts.py`, scores or graph rules in `core.py`, or experiment conditions in `reproduce.py`. Preserve the released KSC artifacts and use a new output directory and prompt version for changed inference settings. Never replace a failed reference check with archived result values.

The eigensolver guards in `spectral_cluster` are scoped to a serial call. Use separate processes or Slurm jobs for parallel clustering evaluations; API request workers only parallelize inference.

Run the offline development checks on a compute node when using Slurm:

```bash
python -m pip install -e '.[dev]'
ruff check src tests
ruff format --check src tests
pytest -q
```

The [usage guide](usage.md) contains executable commands, and the [protocol](protocol.md) specifies the experimental settings.
