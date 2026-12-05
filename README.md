# Track- and Stage-Specific Stressors in China's Standardized Residency Training

**Convergent Mixed Methods Study of Multi-Platform Social Media Discourse**

**Authors:** Yuxiang Liu<sup>1,2</sup>, Yuanhang Wang<sup>1,2</sup>, Zhonghuan Li<sup>1</sup>, Yi Heng<sup>1</sup>, Kaichen Zhang<sup>2</sup>, Min Duan<sup>2</sup>, Mao Li<sup>2</sup>, MD, Peiyang Gao<sup>2\*</sup>, MD, PhD  
<sup>1</sup>Chengdu University of Traditional Chinese Medicine, Chengdu, Sichuan, China  
<sup>2</sup>Department of Critical Care Medicine, Hospital of Chengdu University of Traditional Chinese Medicine, Chengdu, Sichuan, China  
<sup>\*</sup>Corresponding author: Peiyang Gao (`gaopy930@126.com`)

---

## Overview

This repository provides the operational codebook, deterministic prompt templates, JSON/GBNF grammar schemas, checksum-verified open-weights GGUF model manifest, aggregated statistical tables, and documented Python and R analysis scripts accompanying our convergent mixed methods study of Standardized Residency Training (*Guipei*, SRT) and "Four-Certificates-in-One" clinical master's integration in China (reporting aligned with **TRIPOD-LLM**, **GRAMMS**, and **SRQR**).

![Figure 1: Study Design, Screening Flow, and Architecture](figures/Figure_1.png)

---

## Quick Verification (Zero External Data Required)

Using Python 3.9+ (standard library only), run the standalone reproducibility verifier from the repository root to check all aggregated tables, composite benchmark scores across 16 open-weights checkpoints, Rogan–Gladen misclassification-adjusted screening proportions, multilevel logistic regression estimates, and embedding manifold statistics:

```bash
python3 verify_published_results.py
```

To regenerate the multi-panel statistical figures (`Figures 2–4`) from the aggregated summary tables in R (`>= 4.4`):

```bash
Rscript environment.R
Rscript post_g4_manuscript_pipeline/step5_generate_r_figures.R
```

---

## Repository Structure

```text
china-srt-discourse-jmir/
├── verify_published_results.py            # 1-command verification of Tables 1–3, S4b, S6, S7 & Figure metrics
├── codebook/
│   ├── operational_codebook.json          # Finalized 6-dimension (Q1–Q6) & 18-theme (T01–T18) codebook
│   └── Supplementary_Table_S1_Codebook_and_Prompts.md
├── manifests/
│   └── model_manifest_sha256.json         # Upstream & runtime SHA256 digests for all 16 GGUF LLMs + 2 embeddings
├── prompts_and_schemas/
│   ├── prompt_templates_and_gatekeeper.md # Deterministic single-item & micro-batch prompts + exclusion reminder
│   ├── single_unit_json_schema.json       # Single-unit JSON schema compiled to GBNF by llama.cpp
│   └── comment_microbatch_18_json_schema.json
├── preprocessing/
│   ├── stage1_clean_and_deid.py           # Offline salted HMAC-SHA256 pseudonymization, regex PII scrub, S0–S2 tiering
│   └── stage2_batch_asr_transcription.py  # Local 16-kHz FunASR (Seaco-Paraformer-Large) + VAD + keyframe OCR
├── colab_g4_bundle/
│   ├── schemas_and_prompts.py             # Prompt builders, GBNF JSON schema generators, post-level chunk aggregator
│   ├── g4_pipeline_runner.py              # Deterministic llama.cpp runner (temp=0.0, top_p=1.0, seed=20261202)
│   └── eval_gold_480.py                   # 1,000-bootstrap CIs, Gwet AC1, Cohen kappa, Macro/Micro-F1, McNemar tests
├── post_g4_manuscript_pipeline/
│   ├── step1_cross_family_arbitration.py  # 5-family odd majority arbitration on discordant core subcorpus items
│   ├── step1c_pure_human_gold480_evaluation.py # Dual-clinician blind IRR & third-physician adjudicated benchmark
│   ├── step2_corpus_stats_and_models.py   # Thread-clustered GLM, 9-stratum MH, backfill, 2-phase IPW, Gemma-4 split, QBA
│   ├── step3_umap_triangulation.py        # Mean-centered 4,096-d cosine coherence, PCA-50, K=18 Hungarian & 2D UMAP
│   ├── step_peer_review_supplemental_stats.py # Rogan–Gladen, lexical cue audit, IPW decomposition, 10,000 block permutations
│   ├── step5_generate_r_figures.R         # Native R ggplot2/patchwork vector scripts for Figures 2–4
│   ├── build_fig1_omnigraffle.py          # Parameterized study architecture diagram specification (Figure 1)
│   └── outputs/                           # Privacy-verified aggregated statistical tables & cosine matrices (zero raw text)
├── figures/                               # 300-DPI publication figures (Figure_1.png – Figure_4.png)
├── requirements.txt                       # Python dependencies for full pipeline execution
├── environment.R                          # R package installer/checker for Figures 2–4
├── CITATION.cff                           # Citation metadata
├── .zenodo.json                           # Zenodo archival metadata
└── LICENSE                                # MIT (code) / CC BY 4.0 (codebook & aggregated tables)
```

---

## Privacy, Ethics, and Data Governance (`Tier S0–S2`)

Under the Declaration of Helsinki, Article 32 of China's 2023 *Measures for Ethical Review of Life Science and Medical Research Involving Humans*, and our three-tier crisis and reverse-search privacy protocol:

- **No Raw Social Media Text or Crisis Records in This Repository:** Raw social media posts/comments (`N = 66,727` primary units and `N = 3,795` external check units), offline HMAC-SHA256 salt keys, and all **37 unique acute psychological crisis disclosures (`Tier S2`)** are **strictly excluded** from redistribution.
- **Open Aggregated Artifacts Included Here:** All aggregated statistical tables, multi-lineage benchmark evaluation summaries, correlation/cosine matrices, codebook definitions, deterministic prompts, GBNF schemas, and GGUF `SHA256` manifests are included in full.
- **Controlled Academic Access (`Tier S0` Analytical Metadata):** De-identified `Tier S0` analytical metadata are available from the corresponding author (`gaopy930@126.com`) upon reasonable academic request under a data-use agreement prohibiting reidentification.

---

## License

Source code is licensed under the [MIT License](LICENSE). The operational codebook and aggregated statistical tables are provided under CC BY 4.0.
