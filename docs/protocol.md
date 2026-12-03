# KSC experimental protocol

This release preserves the submitted KSC method. The newer stepwise C prompt and subsequent embedding-refinement objectives are different experiments.

## Inputs and datasets

| Package ID | Task | N | K |
|---|---|---:|---:|
| bank77 | BANKING77 banking intent | 3,080 | 77 |
| clinic | CLINC150 assistant intent | 4,500 | 150 |
| goemo | GoEmotions emotion | 2,984 | 27 |
| massive_D | MASSIVE assistant domain | 2,974 | 18 |
| massive_I | MASSIVE assistant intent | 2,974 | 59 |

Check `assets/ksc/manifest.json` for the authoritative frozen N/K. These are the experimental subsets, not the complete upstream datasets. MASSIVE domain and intent use two label views of the same documents. A public dataset download alone does not reproduce the frozen ordering/subset.

The main experiment used 1,536-dimensional `text-embedding-3-small` vectors as stored. Retrieval uses squared Euclidean distance on those original vectors, excluding self, with original row index breaking exact distance ties. Cosine is the embedding-only graph's **edge weight**, not the nearest-neighbor search metric.

For fresh corpora, `prepare` uses the same retrieval arithmetic and a label-free SHA256 candidate permutation. Its fingerprint is derived from the supplied documents, embeddings and criterion. To preserve the historical displayed order exactly, supply the frozen `inputs.npz`; the saved paper reproduction never recomputes candidate order.

## Prompt and LLM

- Main model: `gpt-5-mini-2025-08-07`, reasoning effort `medium`, no temperature override.
- Original prompt version: `raw20-joint-ranking-cutoff-same-f1-one-example-v1`.
- One response supplies a permutation of C001–C020 and an integer cutoff 0–20.
- The prompt requests expected SAME-class F1 and contains one hypothetical eight-item example. No document's gold label is provided.
- IDs identify candidates, not rank positions. The output permutation is mapped back to document row indices before scoring.
- Initial completion limit: 4,000; truncated/empty replies may increase up to 8,000. Two regular parse retries; remaining truncation retry can jump to the cap. No voting or metric-based regeneration.
- The original run used direct Chat Completions. A fresh live run depends on the current API's model availability; no replacement model is silently selected.

The packaged model-comparison decisions additionally cover Gemini-3.1-Flash-Lite and non-thinking Qwen3.5-9B / Qwen3.5-35B-A3B-FP8. Offline reproduction uses their saved valid decisions and makes no provider calls. The fresh API runner is an OpenAI Chat Completions implementation; native Gemini/vLLM deployment is not provisioned here.

## Graph

For rank r starting at 1 and cutoff c:

```
s(r,c) = sigmoid((c + 0.5 - r) / 0.5)
A[i,j] = s(rank_i(j), cutoff_i) for candidate j; otherwise 0
W = (A + A.T) / 2
W[i,i] = 0
```

A cutoff of 2 with four candidates gives approximately `0.9526, 0.7311, 0.2689, 0.0474`.

- This is a continuous weight, not a calibrated probability.
- Candidates outside the cutoff retain small positive weights.
- A single observed direction contributes half its score; two observations contribute their mean.
- No edges outside the original candidate union, MST, threshold pruning, or embedding learning are added.
- Baseline Spectral uses one cosine weight per unordered union-KNN20 pair, `max(B,B.T)`. This is intentionally different from LiRAC's arithmetic symmetrization.

## Spectral clustering and evaluation

Use scikit-learn **1.4.2**, float64 CSR affinity, normalized Laplacian, `affinity='precomputed'`, `eigen_solver='arpack'`, `eigen_tol='auto'`, `n_components=K`, `assign_labels='cluster_qr'`, seeds 0–9, and one numerical thread. Do not append K-means. ARPACK failures raise an error instead of silently switching to LOBPCG or a dense solver.

- ACC: optimal one-to-one Hungarian correspondence between predicted cluster IDs and gold class IDs.
- NMI: scikit-learn arithmetic entropy normalization; no Hungarian remapping is needed.
- ARI: also saved as a diagnostic.
- Scores are percentages in this package. Dataset macro means weight each task equally.
- Ten solver seeds reuse **one frozen LLM response set**. They do not measure variability across independent LLM runs.

The original environment used Python 3.10.20, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.4.2 and MKL. A pip installation may use a different BLAS. `--verify` measures and reports the resulting agreement rather than promising universal bitwise equality.

## Ablations (Table 2)

- `gpt5mini`: saved LLM ranking and per-document cutoff.
- `fixed_cutoff`: same saved LLM ranking, c=10 for every document, sigmoid center 10.5.
- `embedding_order`: original embedding-nearest candidate order, c=10 everywhere.

All preserve the candidate set and spectral backend. The last two do not mean deleting boundary edges or converting weights to 0/1.

## Anchor budgets (Figure 2)

For each dataset, sampling seeds 0–4 create `numpy.random.RandomState(seed).permutation(N)`. A budget p selects the first `floor(N*p/100)` rows. The subsets are nested within each seed.

All N documents remain graph nodes. For every unordered pair:

1. If either endpoint provides a selected-anchor LLM observation, use `(A_ij+A_ji)/2`, treating an unobserved direction as zero.
2. Otherwise retain the original union-cosine baseline weight.

For 0% and 100%, there is one distinct graph each; for 10/30/50% there are five sampling graphs each. Every graph uses ten spectral seeds. First average solver repeats, then sampling repeats; finally average the five datasets. The released curve is the corrected, main-symmetrization-matched run whose 100% endpoint is exactly LiRAC (66.51 / 73.56), rather than the superseded 66.33 / 73.33 curve.

## Scope

The implementation is a standalone extraction of the original experimental logic. It does not import private paths or other local research folders. Results for other authors' methods appear in the supplied paper, but independent reproductions of those methods are not executed by this package.
