# COPD-DeepLearning Agent Guide

## Project Intent

This repository supports a research project on COPD severity prediction using multimodal NHANES data. The scientific goal is to build and evaluate models for six-level ordinal COPD status:

- Rank 0: Normal
- Rank 1: Pre-COPD
- Rank 2: PRISm
- Rank 3: Mild COPD
- Rank 4: Moderate COPD
- Rank 5: Severe COPD

The project uses NHANES 2009-2010 and 2011-2012 data where possible, linked by `SEQN`.

## Repository Structure

- `01-Data_Raw/`: raw NHANES XPT, SAS7BDAT, and oral microbiome files. Treat as read-only.
- `02-Data_Processed/`: generated `.csv` and `.npy` artifacts for labels, modality matrices, aligned cohorts, and split indices.
- `03-Code/`: preprocessing, alignment, and visualization scripts.
- `04-Plots/`: generated exploratory and publication-style plots.
- `05-Agent_Guidance/`: project-specific agent guidance and recommended local Skills.
- `implementation_plan.md`: original project design and methodological notes.

## Current Data Facts

As of the latest inspection:

- `labels.csv`: 13,343 labeled samples.
- `modality1_tabular.npy`: shape `(13343, 107)`.
- `modality2_spirometry.npy`: shape `(13343, 2, 1200)`.
- `modality3_microbiome.npy`: shape `(8171, 186)`.
- `aligned_tabular.npy`: shape `(8171, 107)`.
- `aligned_spirometry.npy`: shape `(8171, 2, 1200)`.
- `aligned_microbiome.npy`: shape `(8171, 186)`.
- `aligned_labels.npy`: shape `(8171,)`.
- Split indices exist: `train_idx.npy` `(5719,)`, `val_idx.npy` `(1226,)`, `test_idx.npy` `(1226,)`.

Aligned split class counts:

- Train: `{0: 3458, 1: 542, 2: 1333, 3: 157, 4: 190, 5: 39}`
- Val: `{0: 741, 1: 116, 2: 286, 3: 34, 4: 40, 5: 9}`
- Test: `{0: 742, 1: 116, 2: 285, 3: 34, 4: 41, 5: 8}`

## Methodological Guardrails

- Keep `SEQN` alignment explicit. Every matrix row must be traceable to the corresponding `SEQN` and `COPD_Rank`.
- Do not modify `01-Data_Raw/`.
- Do not overwrite processed artifacts unless the user explicitly asks for regeneration and the intended outputs are clear.
- Medical definition changes must be called out clearly. In particular, `00_build_label.py` uses bronchodilator values when available and falls back to baseline spirometry when bronchodilator values are missing.
- Do not let validation or test data participate in any fitted preprocessing for future modeling. Imputers, scalers, feature selectors, PCA/PCoA alternatives, and model hyperparameters must be fit on train data only unless the user explicitly asks for exploratory, non-final analysis.
- Use the saved `train_idx.npy`, `val_idx.npy`, and `test_idx.npy` for formal modeling results. Do not silently replace them with a new random split.
- Treat Rank 5 as a small-sample class. Always inspect per-class metrics, especially recall for Rank 5.

## Script Map

- `00_build_label.py`: builds six-rank COPD labels from spirometry, demographics/body measurements, and RDQ symptoms.
- `01_process_tabular.py`: extracts clinical tabular features and applies imputation, scaling, and one-hot encoding.
- `02_process_spirometry.py`: selects best spirometry trials and creates dual-channel volume/flow tensors.
- `03_process_microbiome.py`: creates CLR genus, Alpha diversity, and Beta PCoA microbiome features.
- `04_align_multimodal_data.py`: aligns three modalities and labels by `SEQN`, then creates stratified train/val/test split indices.
- `05_generate_visualizations.py`, `02_visualize_spirometry.py`, `03_visualize_microbiome.py`, `06_analyze_pathogens.py`: exploratory and visualization scripts.

## Validation Checklist

Before reporting results or changing data-processing logic:

- Confirm expected shapes for all loaded arrays.
- Check for NaN and Inf values.
- Check `SEQN` row alignment across modalities and labels.
- Check class distributions overall and per split.
- Check split index ranges and ensure train, val, and test are mutually exclusive.
- Report whether any preprocessing step was fit before or after the split.

## Environment Notes

The default `python` observed in this workspace points to `C:\Applications\miniconda3\envs\COPD\python.exe`. Before rerunning preprocessing or plotting scripts, fix the Python environment and document dependencies with `requirements.txt` or `environment.yml`.
