---
name: copd-project-review
description: Review, summarize, or audit the COPD-DeepLearning research project. Use when Codex needs to explain the scientific intent, current repository state, completed data products, methodological risks, next-step roadmap, or prepare mentor-facing research progress summaries for the NHANES COPD multimodal project.
---

# COPD Project Review

## Workflow

Start with read-only inspection. Prefer these sources:

1. `implementation_plan.md`
2. `AGENTS.md`
3. `03-Code/*.py`
4. `02-Data_Processed/*.npy` and `labels.csv` shapes
5. `04-Plots/` file list

Do not infer current status from the plan alone. Confirm script behavior and artifact shapes from the repository.

## Review Focus

Frame the project as NHANES 2009-2012 multimodal COPD ordinal severity prediction using:

- clinical tabular features,
- dual-channel spirometry waveforms,
- oral microbiome features,
- six-rank labels linked by `SEQN`.

When writing a report, organize around:

- research goal and clinical motivation,
- completed data engineering,
- current artifact facts,
- scientific and engineering risks,
- recommended next steps.

## Required Checks

Mention these if relevant:

- label count and Rank 0-5 distribution,
- aligned cohort size and split counts,
- modality dimensions,
- `SEQN` alignment assumptions,
- current environment reproducibility gaps,
- small Rank 5 sample size,
- whether preprocessing appears exploratory or final-model safe.

## Output Style

Use concise Chinese prose by default. Keep file paths and artifact names in English. Distinguish repository facts from recommendations.

