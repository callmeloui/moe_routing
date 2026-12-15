# Mechanistic Interpretability of Routing in Sparse Mixture-of-Experts

Experimental codebase and summary results for the Master's thesis:

> **Mechanistic Interpretability of Routing in Sparse Mixture-of-Experts**
> Leonard Engmann — M.Sc. Computational Science, Hasso Plattner Institute / University of Potsdam (2026)

A condensed version of the core findings (Chapters 4–5) appears at the ICML 2026 Workshop on Philosophy of Science Meets Machine Learning (PhilML) under the title *"From Observation to Intervention: A Causal Audit of Expert Importance in Mixture-of-Experts Models."*

---

## Overview & Thesis Mapping

The codebase is organized directly around the six research questions of the thesis:

| Research Question | Thesis Sections | Models | Experiment Script(s) | Precomputed Results |
| :--- | :--- | :--- | :--- | :--- |
| **RQ1**: Lexical vs. Contextual Routing | §4.2, §5.2 | OLMoE | `experiments/rq1_lexical_vs_contextual/` | `results/rq1_lexical_vs_contextual/` |
| **RQ2**: Metric Validity via Per-Token Ablation & Routing-Weight Control | §4.4–4.6, §5.3, App. A–B | OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite | `experiments/rq2_metric_validity/` | `results/rq2_metric_validity/` |
| **RQ2-A**: Hidden-State Redistribution Analysis | §4.7, §5.4, App. A.3 | OLMoE, Qwen1.5-MoE | `experiments/rq2a_redistribution/` | `results/rq2a_redistribution/` |
| **RQ2-B**: Pairwise Expert Interaction | §4.9, §5.5 | OLMoE (16 layers) | `experiments/rq2b_pairwise_interaction/` | `results/rq2b_pairwise_interaction/` |
| **RQ2-C**: Progressive Ablation Stress Test | §4.8, §5.6, App. C | OLMoE (L0, 1, 7, 8, 9, 15) | `experiments/rq2c_progressive_ablation/` | `results/rq2c_progressive_ablation/` |
| **RQ3**: Linguistic Function Specialization | §4.10, §5.7 | OLMoE (16 layers × 6 categories) | `experiments/rq3_linguistic_specialization/` | `results/rq3_linguistic_specialization/` |

---

## Models Audited

All models are loaded from the Hugging Face Hub at runtime; no model checkpoints are bundled in this repository (see Thesis Table 4.1):

| Model | Hugging Face ID | MoE Layers | Routed Experts | Top-$k$ | Act. Rate | Shared Experts |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **OLMoE-1B-7B** (primary) | `allenai/OLMoE-1B-7B-0924` | 16 | 64 | 8 | 12.5% | 0 |
| **Qwen1.5-MoE-A2.7B** | `Qwen/Qwen1.5-MoE-A2.7B` | 24 | 60 | 4 | 6.7% | 1 |
| **DeepSeek-V2-Lite** | `deepseek-ai/DeepSeek-V2-Lite` | 26 (L1–26; L0 dense) | 64 | 6 | 9.4% | 2 |

Loading Qwen1.5-MoE and DeepSeek-V2-Lite requires `trust_remote_code=True`. Shared experts are excluded from all ablation experiments.

---

## Repository Structure

```text
moe_routing/
├── README.md
├── requirements.txt
├── .gitignore
├── experiments/
│   ├── rq1_lexical_vs_contextual/
│   │   ├── run_lexical_vs_contextual.py          # BLiMP cross-phenomenon, lexically identical pairs, WikiText-2
│   │   └── run_sense_routing.py                  # Word-in-Context (WiC, n=5,684 pairs)
│   ├── rq2_metric_validity/
│   │   ├── per_token_ablation_olmoe.py           # Single-layer per-token ablation (OLMoE)
│   │   ├── per_token_ablation_deepseek.py        # Single-layer per-token ablation (DeepSeek)
│   │   ├── routing_weight_control_olmoe.py       # Per-token routing-weight control (OLMoE, 5 layers)
│   │   ├── routing_weight_control_deepseek.py    # Per-token routing-weight control (DeepSeek, 5 layers)
│   │   ├── validation_qwen.py                    # Combined per-token ablation + control (Qwen, 5 layers)
│   │   └── drivers/
│   │       ├── run_per_token_ablation_multi_layer_olmoe.py
│   │       └── run_per_token_ablation_multi_layer_deepseek.py
│   ├── rq2a_redistribution/
│   │   ├── redistribution_olmoe.py               # Single-layer hidden-state redistribution (OLMoE)
│   │   ├── redistribution_qwen.py                # 5-layer hidden-state redistribution (Qwen)
│   │   └── drivers/
│   │       └── run_redistribution_all_layers.py
│   ├── rq2b_pairwise_interaction/
│   │   └── run_pairwise_interaction.py           # Full 16-layer pairwise ablation sweep (OLMoE)
│   ├── rq2c_progressive_ablation/
│   │   └── progressive_ablation_olmoe.py         # Progressive top-k ablation stress test (OLMoE)
│   └── rq3_linguistic_specialization/
│       └── run_linguistic_specialization.py      # 4-phase spaCy annotation, routing, analysis & 16×6 grid ablation
└── results/
    ├── rq1_lexical_vs_contextual/                # Summary JSONs & figure (raw per-pair WiC dump excluded)
    ├── rq2_metric_validity/                      # olmoe/, qwen/, deepseek/ JSON & CSV outputs
    ├── rq2a_redistribution/                      # olmoe/ (16 layers) & qwen/ (5 layers) summaries
    ├── rq2b_pairwise_interaction/                # Consolidated rq2b_all.json, per-layer CSVs, depth plots
    ├── rq2c_progressive_ablation/                # Aggregated progressive_ablation_summary.csv
    └── rq3_linguistic_specialization/            # 16×6 grid JSON, Cramér's V CSV/plot, per-layer analyses & heatmaps
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For **RQ3** (linguistic annotation with spaCy):

```bash
python -m spacy download en_core_web_sm
```

### `transformers` Version Note (Thesis §4.11)

- **RQ2, RQ2-A, RQ2-C** were run with `transformers==4.41.2` (OLMoE) and `transformers>=4.46,<5.0` (Qwen, DeepSeek).
- **RQ2-B** (`run_pairwise_interaction.py`) and **RQ1 WiC** (`run_sense_routing.py`) include forward pre-hooks compatible with `transformers>=5.x` batched `OlmoeExperts` dispatch.

---

## Reproducing the Experiments

All commands below assume you run from the repository root (or from the respective experiment directory as noted). Every script uses fixed seed `42` and WikiText-2 (raw test/validation split), BLiMP, or WiC (`super_glue/wic`).

### RQ1 — Lexical vs. Contextual Routing

```bash
# BLiMP cross-phenomenon, lexically identical pairs, and WikiText-2 variance
python experiments/rq1_lexical_vs_contextual/run_lexical_vs_contextual.py

# Word-in-Context (WiC) word-sense routing test (all 16 layers)
python experiments/rq1_lexical_vs_contextual/run_sense_routing.py
```

### RQ2 — Metric Validity & Routing-Weight Control

```bash
# OLMoE: 5-layer per-token ablation sweep (layers 0, 4, 7, 11, 15)
python experiments/rq2_metric_validity/drivers/run_per_token_ablation_multi_layer_olmoe.py --device cuda

# DeepSeek-V2-Lite: 5-layer per-token ablation sweep (layers 1, 7, 13, 20, 26)
python experiments/rq2_metric_validity/drivers/run_per_token_ablation_multi_layer_deepseek.py --device cuda

# Routing-weight controls (OLMoE & DeepSeek)
python experiments/rq2_metric_validity/routing_weight_control_olmoe.py
python experiments/rq2_metric_validity/routing_weight_control_deepseek.py

# Qwen1.5-MoE: combined per-token ablation + routing-weight control (layers 0, 6, 12, 18, 23)
python experiments/rq2_metric_validity/validation_qwen.py
```

### RQ2-A — Hidden-State Redistribution

```bash
# OLMoE: multi-layer redistribution sweep
python experiments/rq2a_redistribution/drivers/run_redistribution_all_layers.py --device cuda --layers 0 1 7 8 15

# Qwen1.5-MoE: 5-layer redistribution analysis
python experiments/rq2a_redistribution/redistribution_qwen.py
```

### RQ2-B — Pairwise Expert Interaction

```bash
# Full 16-layer sweep on OLMoE (15 highest-coactivation pairs + low-coactivation controls per layer)
python experiments/rq2b_pairwise_interaction/run_pairwise_interaction.py --layers 0-15
```

### RQ2-C — Progressive Ablation Stress Test

```bash
# Cumulative removal of top-k routing-weight experts (k = 1..7) across layers {0, 1, 7, 8, 9, 15}
python experiments/rq2c_progressive_ablation/progressive_ablation_olmoe.py
```

### RQ3 — Linguistic Function Specialization

```bash
# Phase 1: Annotate WikiText-2 validation corpus with spaCy
python experiments/rq3_linguistic_specialization/run_linguistic_specialization.py --phase annotate

# Phase 2–4: Capture routing, analyze specialization, and run 16×6 ablation grid
python experiments/rq3_linguistic_specialization/run_linguistic_specialization.py --phase grid-full --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15

# Consolidate Bonferroni-corrected grid + Cramér's V depth curve
python experiments/rq3_linguistic_specialization/run_linguistic_specialization.py --phase combine-grid
python experiments/rq3_linguistic_specialization/run_linguistic_specialization.py --phase assoc-summary --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15
```

---

## Architecture Verification & Reproducibility Notes

- **Four-Test Verification Suite (§4.5.1, Appendix B)**: Before collecting per-token ablation data, each model runs an embedded verification suite checking (1) per-token cross-entropy agreement with Hugging Face reference loss, (2) no stale state after clearing ablation hooks, (3) position diversity, and (4) position-specific ablation effect. Data collection aborts if any check fails.
- **Excluded Large Caches**: To keep the repository lightweight for GitHub, intermediate raw caches exceeding 10 MB (such as per-layer token routing dumps `routing_layer*.json`, spaCy `annotations.json`, progressive ablation `checkpoint.json` / raw per-token curves, and the raw per-pair WiC dump) are excluded via `.gitignore`. All aggregated statistics, per-layer summaries, CSVs, and thesis-aligned figures are included under `results/`.
- **Hardware**: Experiments were run on a Windows workstation with an NVIDIA RTX 3090 (24 GB VRAM, CUDA, `bfloat16`/`float16`) and a MacBook Pro M3 Pro (MPS/CPU).

---

## Citation

```bibtex
@mastersthesis{engmann2026moerouting,
  author  = {Leonard Engmann},
  title   = {Mechanistic Interpretability of Routing in Sparse Mixture-of-Experts},
  school  = {Hasso Plattner Institute, University of Potsdam},
  year    = {2026},
  month   = {October}
}
```
