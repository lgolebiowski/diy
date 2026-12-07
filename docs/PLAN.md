# Build plan

## Decisions

- Separate modules, one command per step. The notebook is only for exploring results.
- LLM access through OpenRouter with Instructor.
- Generator: `mistralai/mistral-small-2603`. Judge: `google/gemini-3.8-flash`.
- Judge history lives on the record: `TraceRecord.llm_labels`, one per judge prompt version.
- Labeling rules, the same for the human and the judge:
  - D1 is judged on the `answer` field alone, as in the benchmark.
  - Technically wrong instructions fail D1, because following them cannot complete the repair.

## Step 1: generation, built in small steps

Each step is reviewed and checked before the next one starts.

| #   | Adds                                                                  | Check                              | Status |
| --- | --------------------------------------------------------------------- | ---------------------------------- | ------ |
| 1   | `config.py`: settings in one place                                    | Notebook runs                      | Done   |
| 2   | `llm.py`: read the key, one Instructor call that returns a `QAItem`   | One real item prints               | Done   |
| 3   | `prompts.py`: baseline template and topics per category               | Item matches its category          | Done   |
| 4   | `storage.py`: build a `TraceRecord`, save and load JSONL              | Saved record reloads               | Done   |
| 5   | `generate.py`, `pipeline.py`: loop and `generate` / `show` commands   | 5 items, one per category          | Done   |
| 6   | Failures: invalid output vs API errors; `attempts` and `error` fields | Tested against a fake API          | Done   |
| 7   | Safe re-runs: resume, never mix two setups in one run                 | Interrupted run completes          | Done   |
| 8   | Baseline run of 60 items                                              | At least 95% parse, all categories | Done   |

Design:

- One call per item, one prompt template, filled with category and a rotating topic.
- Records are saved to `data/<run>/traces.jsonl` as each item finishes.
- Output that never validates is recorded with `item=None`. API failures are not recorded.
- Invalid output means the model replied but not with a usable item (broken schema, bad JSON, no tool call, cut off). Anything else (bad key, server error, timeout, empty reply) is an API failure and stops the run. Step 7 makes a stopped run resumable.
- `PARSE_RETRIES` (same for every run) lets Instructor ask again after invalid output. `attempts` keeps retries from hiding how often the first try fails.
- `generate --resume` continues a run: saved items (valid or invalid) are skipped. It refuses if the run's records used another prompt variant or model. Not checked: temperature, `PARSE_RETRIES`, prompt wording. Keep those fixed for a run.

## Rules that protect the final comparison

- The baseline prompt stays plain, without deliberate weakening. It needs at least 15% failures.
- The corrected run changes only the prompt: same generator model, same `QAItem` field descriptions.
- Corrected failure rate must be at most a fifth of the baseline's.

## Later steps

Gate, judge, human labeling CLI, analysis and charts, then iteration (judge first, generator second).

## Benchmark (measured)

Source: https://huggingface.co/datasets/dipenbhuva/home-diy-repair-qa (train 4000 + eval 1000).

| Measure                       | Value                                        |
| ----------------------------- | -------------------------------------------- |
| Items per category            | 1000 each (category names match `models.py`) |
| Fail the `QAItem` schema      | 0                                            |
| Answer length, chars          | 686 to 1295, median 989                      |
| `safety_info` length, chars   | 88 to 193, median 130                        |
| Shortest tip per item, chars  | 66 or more                                   |
| Steps per item                | 5 or 6                                       |
| Distinct normalized questions | 1141 of 5000                                 |

Answers are self-contained: they repeat the tools, steps, tips and safety warning.
Use the benchmark as the category distribution reference, not as a source of prompt text for the baseline.

## Baseline run (measured)

Run `baseline`: 60 items, 12 per category, `baseline` prompt, 4.8 minutes, $0.023. The template is now frozen.

| Measure                      | Value                                                                    |
| ---------------------------- | ------------------------------------------------------------------------ |
| Valid items                  | 60 of 60, all on the first try                                           |
| Answer length, chars         | 130 to 1903, median 578; 40 of 60 are under the benchmark minimum of 686 |
| `safety_info` length, chars  | 179 to 430, median 280                                                   |
| Shortest tip per item, chars | 50 to 142, median 95                                                     |
| Steps per item               | 4 to 11, most 5 to 7                                                     |
| Exact duplicate questions    | 0                                                                        |

Schema validity is not the weak point, so the 15% baseline failure target has to come from the 6 quality dimensions.

## Notes for the gate (Step 2)

- Keep pre-check thresholds lenient. A D1 length check near the benchmark minimum would drop short answers before anyone labels them, hiding the failures the baseline should show.
- `safety_info` of at least 80 characters (the spec's example) passes every benchmark item.
