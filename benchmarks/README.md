# Benchmarks and holdouts

- text-holdout-50.jsonl: 50 difficult Spanish evaluation items. Reference and rubric fields are evaluator-only and must never be sent to the model.
- image-holdout-24.jsonl: 24 fixed prompts and seeds for image generation. Preserve prompt, seed, dimensions and settings in every result.
- web-research-holdout-30.jsonl: 30 live-research tasks. Factual answers must be checked against sources available at evaluation time; the rubric tests tool use, provenance, freshness, citation precision and safe recovery.

These are evaluation sets, not training data. If a candidate has seen exact questions/prompts during training or tuning, disclose contamination risk.

These public holdouts are reproducible but not blind. Do not send evaluator rubrics or references to candidate models.
