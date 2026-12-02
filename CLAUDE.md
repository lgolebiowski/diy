# DIY Repair Synthetic Data Pipeline

Pipeline that generates synthetic DIY home-repair Q&A items with an LLM, gates them, labels them, and checks an LLM judge against human labels.

## Layout

- `models.py` — Pydantic models (source of truth for all data shapes)
- `pipeline.ipynb` — the pipeline notebook (config, generation, gate, labeling, judge)
- `data/` — generated items and trace records
- `visualizations/` — charts
- `.venv/` — Python virtualenv

## Pipeline steps

1. **Generate** — LLM produces a `QAItem` per category. At least 50 items per run, generator temperature 0.9. Prompt variants are tracked (e.g. `baseline`, `corrected_v1`).
2. **Gate** — schema validation plus checks (e.g. `safety_info_too_short`, `duplicate`). Result is a `GateResult`.
3. **Human label** — at least 20 items get a `HumanLabel`.
4. **LLM judge** — `JudgeLabel` for each item, judge temperature 0.0 (must be lower than the generator's). Compared with human labels via `TraceRecord.agreement`.

## Data model

- `QAItem`: question, answer, equipment_problem, tools_required, steps (>= 3), safety_info, tips.
- Categories: appliance_repair, plumbing_repair, electrical_repair, hvac_maintenance, general_home_repair.
- Six binary quality dimensions (1 = pass, 0 = fail): answer_completeness, safety_specificity, tool_realism, scope_appropriateness, context_clarity, tip_usefulness. `overall_pass` is true only if all six pass.
- `TraceRecord` is the per-item audit record across all steps.

## Conventions

- Change data shapes in `models.py`, not inline in the notebook.
- `DIMENSIONS` is derived from `DimensionScores`; add or rename dimensions there.
- `GENERATOR_MODEL` and `JUDGE_MODEL` are still `"TBD"`. LLM provider is OpenRouter (key in `.env`).


## Full project spec
The complete assignment brief (goal, six steps, schema, quality dimensions, deliverables) is in `docs/PROJECT_SPEC.md`. It is long, so read it only when you need exact requirements; the summary above covers routine work.
