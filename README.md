# LiRAC

**LLM-Guided Listwise Ranking with Adaptive Cutoffs**<br>
Spectral document clustering with semantic graphs built from LLM judgments.

[Paper](docs/paper.pdf) · [한국어](docs/README.ko.md) · [Quick start](#quick-start) · [Usage guide](docs/usage.md) · [Experimental protocol](docs/protocol.md)

[![Offline checks](https://github.com/MinSeok-e/LiRAC/actions/workflows/test.yml/badge.svg)](https://github.com/MinSeok-e/LiRAC/actions/workflows/test.yml)

## Overview

Embedding similarity can miss distinctions that matter for clustering, such as different intentions expressed with similar words. **LiRAC uses an LLM to refine the input graph for spectral clustering**, while keeping the document embeddings fixed.

For each document, LiRAC retrieves **20 nearest neighbors**, asks the LLM to return their **ranking and same-category cutoff in one response**, and converts these decisions into **sigmoid edge weights**. The graph is then symmetrized and partitioned with spectral clustering using `cluster_qr`.

![LiRAC: candidate retrieval, listwise ranking and cutoff, sigmoid graph, and spectral clustering](docs/overview.svg)

Gold labels are used **only for evaluation**; the number of clusters **K is supplied**. The LLM predicts ranks and a cutoff, rather than numerical edge weights or cluster assignments.

This repository accompanies the KSC paper **Spectral Clustering with LLM-Based Document Semantic Graphs** (거대언어모델 기반 문서 의미 그래프를 활용한 스펙트럴 군집화). It includes the implementation, saved LLM decisions, and artifacts for offline reproduction.

## Main results

Unweighted averages over BANK77, CLINC, GoEmo, Massive-D, and Massive-I. Scores are percentages.

| Method | Mean ACC | Mean NMI |
|:---|---:|---:|
| Spectral — union KNN20 cosine | 59.90 | 67.12 |
| **LiRAC — GPT-5-mini** | **66.51** | **73.56** |
| w/o cutoff | 65.17 | 71.83 |
| w/o cutoff & listwise ranking | 58.65 | 66.64 |

LiRAC improves mean ACC by **6.61 percentage points** and mean NMI by **6.44 percentage points** over the spectral baseline.

<details>
<summary>Per-dataset results</summary>

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th colspan="2">BANK77</th><th colspan="2">CLINC</th><th colspan="2">GoEmo</th>
      <th colspan="2">Massive-D</th><th colspan="2">Massive-I</th>
      <th rowspan="2">Mean ACC</th><th rowspan="2">Mean NMI</th>
    </tr>
    <tr>
      <th>ACC</th><th>NMI</th><th>ACC</th><th>NMI</th><th>ACC</th><th>NMI</th>
      <th>ACC</th><th>NMI</th><th>ACC</th><th>NMI</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>Spectral</td><td>72.95</td><td>84.94</td><td>85.96</td><td>93.16</td><td>20.91</td><td>17.70</td>
      <td>63.62</td><td>67.33</td><td>56.05</td><td>72.46</td><td>59.90</td><td>67.12</td>
    </tr>
    <tr>
      <td><strong>LiRAC</strong></td><td>73.60</td><td>88.45</td><td>87.51</td><td>96.54</td><td>28.08</td><td>26.23</td>
      <td>72.33</td><td>75.16</td><td>71.02</td><td>81.41</td><td><strong>66.51</strong></td><td><strong>73.56</strong></td>
    </tr>
  </tbody>
</table>

</details>

[Full result CSVs and validation](docs/validation.md) · [Evaluation definitions](docs/protocol.md#spectral-clustering-and-evaluation)

## Quick start

**Reproduce the paper's saved experiment on CPU — no API key, GPU, or dataset download required.**

Use **Python 3.10** for the reference environment. Python 3.11–3.12 are also allowed by the package; see [environment notes](docs/usage.md#environment).

```bash
git clone https://github.com/MinSeok-e/LiRAC.git
cd LiRAC

python -m venv .venv
source .venv/bin/activate
python -m pip install -e .

# Start with BANK77.
lirac reproduce --dataset bank77 --suite main --verify --output outputs/bank77

# Reproduce all five datasets.
lirac reproduce --dataset all --suite main --verify --output outputs/main
```

On Windows, activate the environment with `.venv\Scripts\activate`. On Slurm systems, install and run within a compute allocation; see the [batch example](examples/reproduce.sbatch).

The command loads **saved rankings and cutoffs**, rebuilds the graph, **reruns spectral clustering**, and evaluates the new assignments. It does not simply display archived scores. The spectral baseline uses the saved union-cosine graph.

Results are written to `dataset_results.csv`, `macro_results.csv`, and `table.html`, alongside per-seed results, graphs, and assignments. `--verify` checks the recomputed ACC/NMI against the reference values and reports any mismatch.

### Additional experiments

| Suite | What it reproduces |
|:---|:---|
| `main` | LiRAC and the spectral baseline |
| `ablation` | The contributions of ranking and adaptive cutoff |
| `models` | Saved GPT-5-mini, Gemini, Qwen 9B, and Qwen 35B decisions |
| `budget` | Random-anchor ratios of 0%, 10%, 30%, 50%, and 100% |
| `all` | All of the above |

```bash
lirac reproduce --suite ablation --verify --output outputs/ablation
```

All suites run offline. Each graph is evaluated with ten spectral seeds; partial-anchor experiments also use five sampling seeds. See the [usage guide](docs/usage.md#reproduce-the-paper) for commands and output details.

## Use your own documents

The fresh-data pipeline is:

```text
JSONL documents → embed → prepare → rank → cluster
```

Supply at least **21 documents**, a natural-language clustering criterion, and the desired number of clusters. The repository includes a [24-document synthetic example](examples/documents.jsonl).

**[Follow the step-by-step guide →](docs/usage.md#run-on-your-own-documents)**

`embed` and `rank` make paid API requests. `prepare` and `cluster` run locally. Existing embeddings can be reused, and valid ranking responses are cached. Fresh LLM responses may differ from those used in the paper.

## Paper configuration

| Component | KSC setting |
|:---|:---|
| Embeddings | `text-embedding-3-small`, 1,536 dimensions, frozen |
| Candidate retrieval | 20 nearest neighbors by squared Euclidean distance; self excluded |
| Main LLM | `gpt-5-mini-2025-08-07`, reasoning effort `medium` |
| Prompt | Joint ranking + cutoff, with F1 instruction and a synthetic example |
| Edge weights | Sigmoid centered at `cutoff + 0.5`, temperature `0.5` |
| Symmetrization | `W = (A + A.T) / 2` |
| Clustering | Spectral clustering, ARPACK, `cluster_qr` |

[Exact prompt](prompts/ksc_joint_f1_example.txt) · [Dataset criteria](src/lirac/prompts.py) · [Full protocol](docs/protocol.md)

This release preserves the **KSC experiment version**. Later prompt-C, embedding-refinement, and global-reassignment experiments are separate work. The package reproduces LiRAC and the spectral control; the other methods reported in the paper require their own implementations.

## Documentation

| Document | Contents |
|:---|:---|
| [한국어 안내](docs/README.ko.md) | 연구 소개와 빠른 실행 |
| [Usage guide](docs/usage.md) | Installation, reproduction, custom data, API settings, and caching |
| [Code guide](docs/code_guide.md) | File responsibilities, array shapes, data flow, and optimization notes |
| [Experimental protocol](docs/protocol.md) | Dataset subsets, graph construction, seeds, metrics, and ablations |
| [Artifact reference](docs/artifacts.md) | Saved rankings, cutoffs, graphs, and file formats |
| [Validation](docs/validation.md) | Reproduction checks and result files |
| [Source trace](docs/source_trace.md) | Relationship to the original experiment code |

For development, follow the [code guide](docs/code_guide.md). Formatting, lint checks, tests, and CI run offline without credentials.

## Paper, data, and license

Please cite **Spectral Clustering with LLM-Based Document Semantic Graphs** when using this work. The [included PDF](docs/paper.pdf) is the KSC manuscript; final bibliographic details are not yet provided in this repository.

The experiments use subsets of **BANKING77, CLINC150, GoEmotions, and MASSIVE**. The release includes numeric reproduction artifacts and anonymous evaluation labels; raw document texts, original embedding arrays, API credentials, and reasoning traces are not included. See the [artifact reference](docs/artifacts.md) for details.

No license is specified in this repository yet.
