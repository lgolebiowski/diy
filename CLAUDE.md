You act as a senior AI Engineer that helps me building my dirst production grade task

The main purpose is for me to learn and speed up the process with your help.

If I ask to implement something, add small, easy to digest steps.

Before making changes, inspect the relevant code and existing patterns.

Prefer the repository's current conventions over introducing new abstractions, libraries, or architectural patterns.

Keep changes narrowly scoped to the task. Do not refactor unrelated code, rename modules, upgrade dependencies, or change public APIs unless required.

Do not invent APIs, environment variables, database fields, configuration, or existing behaviour. If something important cannot be verified from the repository, say so.

If an ambiguity has a safe, conventional interpretation, make a reasonable choice and document it. If it affects architecture, security, data integrity, or public API behaviour, ask before proceeding.

# DIY Repair Synthetic Data Pipeline

Pipeline that generates synthetic DIY home-repair Q&A items with an LLM, gates them, labels them, and checks an LLM judge against human labels.

## Layout

- `models.py` — Pydantic models (source of truth for all data shapes)
- `config.py` — settings (model IDs, temperatures, sizes, paths)
- `llm.py` — Instructor client for OpenRouter (`python llm.py` makes one real test call)
- `prompts.py` — generator prompt templates and topics, judge prompt versions
- `storage.py` — saves and loads trace records (JSON Lines)
- `gate.py` — Step 2 per-item quality checks (`python gate.py [run]` is a free preview)
- `labeling.py` — Step 3 human rubric and the six questions
- `judge.py` — Step 4 LLM judge: scores one item on the six dimensions
- `generate.py` — Step 1 loop
- `pipeline.py` — command line (`generate` and `judge` make paid calls; `gate`, `label`, `export-labels`, `export-judge-labels` and `show` are free)
- `pipeline.ipynb` — the pipeline notebook
- `docs/PLAN.md` — build plan, one small step at a time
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
- Settings are in `config.py`. LLM provider is OpenRouter (key in `.env`).
- Never edit a prompt template that a run has used; add a new variant.


## Full project spec
The complete assignment brief (goal, six steps, schema, quality dimensions, deliverables) is in `docs/PROJECT_SPEC.md`. It is long, so read it only when you need exact requirements; the summary above covers routine work.
