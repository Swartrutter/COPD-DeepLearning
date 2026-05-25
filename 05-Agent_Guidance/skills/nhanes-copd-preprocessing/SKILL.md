---
name: nhanes-copd-preprocessing
description: Work on NHANES COPD preprocessing, label construction, modality processing, and multimodal alignment for this repository. Use when Codex needs to inspect, modify, validate, or explain scripts from 00_build_label.py through 04_align_multimodal_data.py, including SEQN alignment, COPD Rank labels, spirometry tensors, tabular features, microbiome CLR/Alpha/Beta PCoA features, and train/val/test split integrity.
---

# NHANES COPD Preprocessing

## Core Rules

- Treat `01-Data_Raw/` as read-only.
- Preserve `SEQN` as the join key across every modality and label table.
- Make every output row order reproducible and traceable to `*_seqn.npy`.
- Never silently change COPD label definitions.
- For formal modeling, fit imputation, scaling, feature selection, and dimensionality reduction on training data only.

## Domain Logic

Label construction:

- Rank 0/1 split depends on RDQ symptoms: cough, phlegm, or wheeze.
- PRISm is `FEV1/FVC >= 0.7` and `FEV1%pred < 80`.
- COPD ranks use `FEV1/FVC < 0.7` and FEV1 percent-predicted thresholds.
- Current code uses bronchodilator spirometry when present and baseline fallback when bronchodilator values are missing. Any report or method text must state this.

Spirometry:

- Use best trial selection by type, quality, plateau, and point count.
- Output shape is expected as dual-channel `(N, 2, 1200)` with volume and flow.
- Keep channel order documented whenever models or plots consume the tensor.

Microbiome:

- Expected processed feature set is genus CLR features plus Alpha diversity summaries plus Beta diversity PCoA.
- Current processed microbiome shape is `(8171, 186)`.
- Avoid treating zeros in relative abundance as missing values.

Alignment:

- Use intersection of modality `SEQN` arrays and labels.
- Save aligned arrays and split indices together.
- Formal split ratio is 70/15/15 stratified by `COPD_Rank` with seed 42.

## Validation

After preprocessing changes, check:

- array shapes,
- NaN and Inf counts,
- `SEQN` consistency between arrays and labels,
- class distributions overall and by split,
- mutually exclusive train/val/test indices,
- whether any fitted preprocessing used non-train data.

Report exact counts and shapes in the final response.

