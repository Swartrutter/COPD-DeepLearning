---
name: copd-multimodal-modeling
description: Build, review, or plan machine learning models for the COPD-DeepLearning project. Use when Codex needs to design or implement single-modality baselines, multimodal fusion models, ordinal COPD classification, train/validation/test evaluation, ablation studies, or interpretability workflows using the aligned NHANES tabular, spirometry, and microbiome arrays.
---

# COPD Multimodal Modeling

## Data Contract

Use these aligned artifacts for formal modeling:

- `aligned_tabular.npy`: clinical features, shape `(8171, 107)`.
- `aligned_spirometry.npy`: spirometry tensor, shape `(8171, 2, 1200)`.
- `aligned_microbiome.npy`: microbiome features, shape `(8171, 186)`.
- `aligned_labels.npy`: labels, shape `(8171,)`.
- `train_idx.npy`, `val_idx.npy`, `test_idx.npy`: fixed stratified split indices.

Do not replace the saved split for formal results unless the user explicitly asks.

## Modeling Order

Start simple and make comparisons fair:

1. Tabular-only baseline.
2. Spirometry-only baseline.
3. Microbiome-only baseline.
4. Pairwise fusion baselines.
5. Three-modality fusion.
6. Ablation and interpretability.

Use the same split, metric set, and random seed policy across all comparisons.

## Recommended Architectures

- Tabular: logistic regression, random forest, gradient boosting, MLP, or FT-Transformer-style model.
- Spirometry: 1D CNN, ResNet-style 1D network, or TCN over `(2, 1200)`.
- Microbiome: regularized linear model, tree model, or MLP.
- Fusion: concatenate embeddings first; add gated or attention fusion only after baselines are established.

## Metrics

Always include class-sensitive and ordinal-aware metrics:

- macro-F1,
- balanced accuracy,
- per-class precision/recall/F1,
- quadratic weighted kappa,
- ordinal MAE,
- confusion matrix,
- Rank 5 recall.

Accuracy alone is not sufficient because the cohort is imbalanced and Rank 5 is very small.

## Leakage Controls

- Fit scalers, imputers, feature selectors, calibration, and thresholds on train only.
- Use validation only for model selection and early stopping.
- Touch test only once for final reporting.
- Save seeds, hyperparameters, and metric outputs for every run.

## Reporting

For each model, report:

- input modalities,
- training split used,
- class weighting or sampling strategy,
- validation metric used for selection,
- final test metrics,
- known limitations, especially Rank 5 sample size.

