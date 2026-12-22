# Training-pathway differences in educational stressors, professional identity, and coping among resident physicians in China: a convergent mixed-methods study

**Authors:** Yuxiang Liu<sup>1,2</sup>, Yuanhang Wang<sup>1,2</sup>, Zhonghuan Li<sup>1</sup>, Yi Heng<sup>1</sup>, Kaichen Zhang<sup>2</sup>, Min Duan<sup>2</sup>, Mao Li<sup>2</sup>, Peiyang Gao<sup>2\*</sup>  
<sup>1</sup>Chengdu University of Traditional Chinese Medicine, Chengdu, Sichuan, China  
<sup>2</sup>Department of Critical Care Medicine, Hospital of Chengdu University of Traditional Chinese Medicine, Chengdu, Sichuan, China  
<sup>\*</sup>Corresponding author: Peiyang Gao (`gaopy930@126.com`)

---

## Overview

This repository provides the operational codebook, deterministic prompt templates, grammar-constrained JSON/GBNF schemas, SHA256-verified matched ~30B dense open-weights GGUF model manifest (`Alibaba Qwen3.8-27B` and `Google Gemma-4-31B-IT`), two-round blinded resident-physician benchmark validation tables, aggregated modified Poisson (`aPR`) and logistic (`aOR`) regression tables, and Python/R scripts accompanying our convergent mixed-methods study of Standardized Residency Training (SRT) pathways in China (**TRIPOD-LLM**, **GRAMMS**, and **SRQR** compliant).

![Figure 1: Study Design, Crisis Governance, Dual-Physician Pathway Validation, and Analytic Cohorts](figures/Figure_1.png)

---

## Quick Verification of Published Aggregates

Clone the repository and run the zero-dependency Python 3.9+ verification script:

```bash
git clone https://github.com/walaoiusreadeawwas5-hue/china-srt-discourse-jmir.git
cd china-srt-discourse-jmir
python3 verify_published_results.py
```

The check verifies primary corpus (`N = 66,727`; `43,838` included narratives) and privacy-tier (`S0 = 61,552`, `S1 = 5,138`, `S2 = 37`) totals, locked physician benchmark pathway accuracy (`0.0%` cross-pathway confusion; `86.8%`–`95.3%` unstated-pathway abstention; `97.2%` full-corpus four-pathway concordance), dual-model concordant four-pathway modified Poisson `aPR` contrasts (`n = 3,092` across `710` parent threads), and centered 4,096-dimensional semantic manifold statistics (`+0.258`, `10,000` parent-thread block permutations `P < .001`). A clean run terminates with `ALL AGGREGATE CONSISTENCY CHECKS PASSED.`

### Regenerate Publication Figures From Aggregated Tables

Install R 4.4+ dependencies via `Rscript environment.R`, then run:

```bash
Rscript post_g4_manuscript_pipeline/step5_generate_bmc_r_figures.R
```

This regenerates `Figure 2` and `Figure 3` (and the `Supplementary Figure S1b` cluster-theme alignment matrix) directly from the aggregated CSV tables in `post_g4_manuscript_pipeline/outputs/bmc_med_educ/` and `post_g4_manuscript_pipeline/outputs/shared_aggregates/` (unit-level UMAP scatter coordinates for `Supplementary Figure S1a` are subject to controlled access below; pre-rendered 300-DPI PNGs for `Figure_1.png`–`Figure_3.png` and `Figure_S1.png` are included in `figures/`).

---

## Repository Structure

```text
china-srt-discourse-jmir/
├── verify_published_results.py                  # Standard-library check of all published aggregates
├── codebook/
│   ├── operational_codebook.json                # Locked 6-dimension & 18-theme operational codebook
│   └── Supplementary_Table_S1_Codebook_and_Prompts.md
├── manifests/
│   └── model_manifest_sha256.json               # SHA256 digests for matched ~30B dense LLMs & embeddings
├── prompts_and_schemas/
│   ├── prompt_templates_and_gatekeeper.md       # Deterministic single-item & micro-batch prompts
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
│   ├── step1c_pure_human_gold480_evaluation.py  # Two-round blind physician IRR & senior adjudication evaluation
│   ├── step_bmc_med_educ_pipeline.py            # Dual-concordant 4-pathway validation, modified Poisson aPR & QBA
│   ├── step5_generate_bmc_r_figures.R           # Native R ggplot2/patchwork vector scripts for Figures 2, 3 & S1
│   ├── build_fig1_bmc_omnigraffle.py            # Editable study-design & pathway-validation diagram (Figure 1)
│   ├── step3_umap_triangulation.py              # Centered 4,096-d cosine coherence, K=18 Hungarian & 2D UMAP
│   └── outputs/                                 # Privacy-verified aggregated CSV/JSON tables & cosine matrices
├── figures/                                     # 300-DPI publication PNGs (Figure_1.png – Figure_3.png, Figure_S1.png)
├── requirements.txt
├── environment.R
├── CITATION.cff
├── .zenodo.json
└── LICENSE
```

---

## Privacy, Ethics, and Data Governance (`Tier S0–S2`)

Under the Declaration of Helsinki, Article 32 of China's 2023 *Measures for Ethical Review of Life Science and Medical Research Involving Humans*, and our three-tier crisis privacy protocol:

- **No Raw Social Media Text or Crisis Records in This Repository:** Raw social media posts/comments (`N = 66,727` primary units and `N = 3,795` external units), offline `HMAC-SHA256` salt keys, and all **37 unique acute psychological crisis disclosures (`Tier S2`)** are excluded from redistribution.
- **Controlled Academic Access (`Tier S0` Analytical Metadata):** De-identified `Tier S0` analytical metadata are available from the corresponding author (`gaopy930@126.com`) upon reasonable academic request under a data-use agreement prohibiting reidentification.

---

## License

Source code is licensed under the [MIT License](LICENSE). The operational codebook and aggregated statistical tables are provided under CC BY 4.0.
