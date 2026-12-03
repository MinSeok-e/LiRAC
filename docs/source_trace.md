# Historical source trace

This repository is a standalone extraction of the KSC experiment, rather than a copy of the entire research workspace. It preserves the prompt, graph arithmetic and spectral settings, removes machine-specific imports, and adds an installable command-line interface. The following paths identify the original experiment folders; they are **provenance identifiers**, not runtime dependencies.

| Released component | Historical source |
|---|---|
| Main prompt, joint ranking/cutoff, model configuration | `experiments/0928_raw20_joint_f1_example/prompt.py`, `run.py` |
| Prompt-specific structured retries | `summaryCentroids/scripts/0806_c1_pair_context_ablation/c1_pipeline.py` |
| Label-free candidate permutation | `summaryCentroids/scripts/0818_label_free_candidate_order/label_free_order_v2.py` |
| Spectral configuration and metric conventions | `summaryCentroids/scripts/0905_full_document_embedding_graph_spectral/spectral_common.py` |
| Baseline union-cosine graph | `KSC/baseline/results/` |
| Fixed boundary with the main LLM ranking | `experiments/0929_final_joint_fixed10_matched/results/` |
| Embedding-ranked fixed-boundary ablation | `experiments/0929_full20_component_ablations/results/` |
| Corrected, main-symmetry-matched sampling experiment | `experiments/1010_anchor_budget_main_symmetry/results/` |
| Gemini comparison | `experiments/1001_joint_f1_gemini31_flash_lite/results/` |
| Qwen3.5-9B comparison | `experiments/1001_joint_f1_openweight_model_ablation/results/` |
| Qwen3.5-35B-A3B-FP8 comparison | `experiments/1002_joint_f1_qwen35_large_nonthinking/results/` |

The frozen artifact manifest records SHA256 digests for packaged inputs and the main original result files. `expected.json` contains full-precision ACC/NMI references from the original result CSVs. These reference values are checked after computing new predictions; they are never substituted for computed results.

No subsequent prompt-C, global-refinement, learned-predictor, or embedding-training experiments are part of this package.
