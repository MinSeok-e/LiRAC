# Frozen reproduction artifacts

Located at `src/lirac/assets/ksc/` and included in built wheels.

`manifest.json` records dataset sizes/K, the original prompt/model, hashes of packaged files, and historical source-file checksums. `expected.json` stores reference ACC/NMI in percent. Reference metrics are used after new clustering, never to construct a graph or choose a prediction.

Each dataset directory contains:

| File | Contents | Role |
|---|---|---|
| `inputs.npz` | `candidates` (N,20), `input_order` (N,20), `labels` (N,) | Fixed embedding retrieval order, shuffled prompt order, evaluation labels |
| `gpt5mini.npz` | `rankings` (N,20), `cutoffs` (N,) | Original main LLM decisions |
| `gemini.npz`, `qwen9b.npz`, `qwen35b.npz` | same two arrays | Model comparison |
| `baseline_cosine.npz` | SciPy float64 CSR graph | Baseline and unobserved-pair fallback in budget experiments |
| `reference_partitions.npz` | GPT-5-mini assignments, shape (10,N) | Agreement check against newly computed spectral assignments |

All document indices are **zero-based row indices** in the same frozen dataset order. `rankings[i,0]` is the top-ranked document index for row i, not a score and not the public prompt ID C001. A cutoff counts the Same prefix; it is in [0,20]. Stored evaluation labels are anonymous integers, with no category names or document texts.

The original raw documents and 1,536-dimensional embedding arrays are not needed to reconstruct the LiRAC graph from these decisions and are not bundled. The baseline graph is provided because regenerating it requires those original vectors. These artifacts also permit the ablations and partial-anchor graph construction without another API call.

## New inference files

- `embed`: numeric embeddings and input-order fingerprint.
- `prepare`: candidate indices, displayed order, document IDs, and a companion JSON configuration.
- `rank`: all rankings/cutoffs in NPZ; per-document JSON response/attempt records and a configuration hash.
- `cluster`: graph, cluster assignment vector, ID-to-cluster JSONL, numerical audit and optional evaluation metrics.

Fresh inference outputs may contain the user's text or model replies and are written under `outputs/`, which is excluded from Git. No credential is stored. Every NPZ is read with `allow_pickle=False`.
