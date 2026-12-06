# Competing institutional logics, stressor profiles, and coping across residency pathways in China: a convergent mixed methods study of online trainee narratives

**Authors:** Yuxiang Liu<sup>1,2</sup>, Yuanhang Wang<sup>1,2</sup>, Zhonghuan Li<sup>1</sup>, Yi Heng<sup>1</sup>, Kaichen Zhang<sup>2</sup>, Min Duan<sup>2</sup>, Mao Li<sup>2</sup>, MD, Peiyang Gao<sup>2\*</sup>, MD, PhD  
<sup>1</sup>Chengdu University of Traditional Chinese Medicine, Chengdu, Sichuan, China  
<sup>2</sup>Department of Critical Care Medicine, Hospital of Chengdu University of Traditional Chinese Medicine, Chengdu, Sichuan, China  
<sup>\*</sup>Corresponding author: Peiyang Gao (`gaopy930@126.com`)

---

## Overview

This reproducibility package accompanies the manuscript prepared for *Human Resources for Health*.

This repository provides the operational codebook, deterministic prompt templates, grammar-constrained JSON/GBNF schemas, SHA256-verified matched ~30B dense open-weights GGUF model manifest (`Alibaba Qwen3.8-27B` and `Google Gemma-4-31B-IT`), aggregated statistical tables (modified Poisson prevalence ratios `aPR` and logistic odds ratios `aOR`), and documented Python and R scripts accompanying our convergent mixed methods study of Standardized Residency Training (*Guipei*, SRT) pathways in China (aligned with **TRIPOD-LLM**, **GRAMMS**, and **SRQR**).

![Figure 1: Study Design, Crisis Governance, Dual-Dense Validation, and Analytical Cohorts](figures/Figure_1.png)

---

## Quick Verification of Published Aggregates

Clone the repository and run the zero-dependency Python 3.9+ verification script:

```bash
git clone https://github.com/walaoiusreadeawwas5-hue/china-srt-discourse-jmir.git
cd china-srt-discourse-jmir
python3 verify_published_results.py
```

The check verifies primary corpus (`N = 66,727`; `43,838` included narratives) and privacy-tier (`S0 = 61,552`, `S1 = 5,138`, `S2 = 37`) totals, modality-weighted locked-test reliability (`92.4%` gate accuracy, `AC1 = 0.919`), full-corpus `Qwen3.8-27B × Gemma-4-31B-IT` agreement (`87.0%` gate agreement; `97.2%` four-track concordance), four-track modified Poisson `aPR` and logistic `aOR` estimates across `n = 4,366` explicit-track resident narratives, and centered 4,096-dimensional semantic manifold statistics (`+0.258`, `10,000` parent-thread block permutations `P < .001`). A clean run terminates with `ALL AGGREGATE CONSISTENCY CHECKS PASSED.`

### Regenerate Publication Figures From Aggregated Tables

Install the R 4.4+ packages via `Rscript environment.R`, then run:

```bash
Rscript post_g4_manuscript_pipeline/step5_generate_hrh_r_figures.R
```

This regenerates `Figure 2` and `Figure 3` directly from the included CSV tables in `post_g4_manuscript_pipeline/outputs/hrh_1c/` (unit-level UMAP scatter coordinates for `Supplementary Figure S1a` are subject to controlled access below; pre-rendered 300-DPI PNGs for `Figure_1.png`–`Figure_3.png` and `Figure_S1.png` are included in `figures/`).

---

## Repository Structure

```text
china-srt-discourse-jmir/
├── verify_published_results.py                  # Standard-library check of published HRH aggregates
├── codebook/
│   ├── operational_codebook.json                # Finalized 6-dimension (Q1–Q6) & 18-theme (T01–T18) codebook
│   └── Supplementary_Table_S1_Codebook_and_Prompts.md
├── manifests/
│   └── model_manifest_sha256.json               # SHA256 digests for matched ~30B dense LLMs & dense embeddings
├── prompts_and_schemas/
│   ├── prompt_templates_and_gatekeeper.md       # Deterministic single-item & micro-batch prompts + gatekeeper
│   ├── single_unit_json_schema.json             # Single-unit GBNF JSON schema
│   └── comment_microbatch_18_json_schema.json
├── preprocessing/
│   ├── stage1_clean_and_deid.py                 # Offline salted HMAC-SHA256 pseudonymization & S0–S2 tiering
│   └── stage2_batch_asr_transcription.py        # Local 16-kHz FunASR (Seaco-Paraformer-Large) & VAD
├── colab_g4_bundle/
│   ├── schemas_and_prompts.py                   # Prompt builders, JSON schema generators & chunk aggregator
│   ├── g4_pipeline_runner.py                    # Deterministic llama.cpp runner (temp=0.0, top_p=1.0, seed=20261202)
│   └── eval_gold_480.py                         # Bootstrap CIs, Gwet AC1, Cohen kappa, Macro/Micro-F1, McNemar
├── post_g4_manuscript_pipeline/
│   ├── step1c_pure_human_gold480_evaluation.py  # Dual-physician blind IRR & senior-physician benchmark evaluation
│   ├── step2_corpus_stats_and_models.py         # Pure uniform primary-coder corpus & sensitivity regression suite
│   ├── step3_umap_triangulation.py              # Centered 4,096-d cosine coherence, K=18 Hungarian & 2D UMAP
│   ├── step_hrh_1c_complete_pipeline.py         # Modified Poisson aPR, Firth sparse-cell, modality post-stratification
│   ├── step5_generate_hrh_r_figures.R           # Native R ggplot2/patchwork vector scripts for Figures 2, 3 & S1
│   ├── build_fig1_hrh_omnigraffle.py            # Editable study-design & validation diagram generator (Figure 1)
│   └── outputs/hrh_1c/                          # Privacy-verified aggregated CSV/JSON tables & cosine matrices
├── figures/                                     # 300-DPI publication PNGs (Figure_1.png – Figure_3.png, Figure_S1.png)
├── requirements.txt
├── environment.R
├── CITATION.cff
├── .zenodo.json
└── LICENSE
```

---

## Privacy, Ethics, and Data Governance (`Tier S0–S2`)

Under the Declaration of Helsinki, Article 32 of China's 2023 *Measures for Ethical Review of Life Science and Medical Research Involving Humans*, and our three-tier crisis and reverse-search privacy protocol:

- **No Raw Social Media Text or Crisis Records in This Repository:** Raw social media posts/comments (`N = 66,727` primary units and `N = 3,795` external units), offline `HMAC-SHA256` salt keys, and all **37 unique acute psychological crisis disclosures (`Tier S2`)** are strictly excluded from redistribution.
- **Controlled Academic Access (`Tier S0` Analytical Metadata):** De-identified `Tier S0` analytical metadata are available from the corresponding author (`gaopy930@126.com`) upon reasonable academic request under a data-use agreement prohibiting reidentification.

---

## License

Source code is licensed under the [MIT License](LICENSE). The operational codebook and aggregated statistical tables are provided under CC BY 4.0.
