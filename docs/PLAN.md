# Build plan

## Decisions

- Separate modules, one command per step. The notebook is only for exploring results.
- LLM access through OpenRouter with Instructor.
- Generator: `mistralai/mistral-small-2603`. Judge: `google/gemini-3.8-flash`.
- Judge history lives on the record: `TraceRecord.llm_labels`, one per judge prompt version.
- Labeling rules, the same for the human and the judge:
  - D1 is judged on the `answer` field alone, as in the benchmark.
  - Technically wrong instructions fail D1, because following them cannot complete the repair.
  - D1 follows the spec literally: the answer text itself must contain the tools, the steps, the safety warning and a tip.
  - D6 passes if at least one tip adds real value. D4 does not fail an unnecessary "call a professional".
  - If truly unsure, label 0 (a doubtful item does not count as good). Every dimension is judged on its own.
  - The full wording is the rubric in `labeling.py`.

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

## Step 2: quality gate, built in small steps

Free code, no LLM calls, the same result on every run. It marks each item passed or dropped, then checks the batch. Only passed items go on to labeling and the judge.

| #   | Adds                                                                                     | Check                                                                            | Status |
| --- | ---------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------ |
| G1  | `GateReport` model in `models.py`, gate settings in `config.py`                          | Report saves and reloads, bad counts refused                                     | Done |
| G2  | `gate.py`: per-item checks                                                               | Fake items each trigger exactly one check; baseline counts match the table below | Done |
| G3  | Duplicate detection (first copy stays)                                                   | Fake duplicates caught, baseline has none                                        | Done |
| G4  | Batch checks and the report: counts before and after the gate, pass rate, category share | Dropping 2 items from one category fails the share rule                          | Done |
| G5  | `pipeline.py gate --run NAME`: writes `gate` into each record plus `gate_report.json`    | Baseline run, same result on a re-run, a simulated crash leaves the file intact  | Done |

Decisions:

- Gate results live in each record's `gate` field (the spec's single trace record per item). The file is rewritten safely: temporary file, then replace. The batch outcome goes to `data/<run>/gate_report.json`.
- Every threshold is a setting in `config.py`, shared by all runs so baseline and corrected stay comparable.
- The category share is measured on the items that pass the gate. The report also gives the counts before the gate.
- Pass rate below `MIN_GATE_PASS_RATE` or a category below `MIN_CATEGORY_SHARE` fails the batch. The spec's response is to iterate the prompt or model and regenerate Step 1, and not to pass the batch to labeling.

Per-item checks. Only the 80-character safety length, the phrase and tool block-lists and a tip length limit are the spec's examples. The rest are my choices, to cover all six dimensions.

| Check                    | Dim | Rule                                                                         | Setting                       | Baseline drops |
| ------------------------ | --- | ---------------------------------------------------------------------------- | ----------------------------- | -------------- |
| `schema`                 |     | The item exists (invalid generations fail here)                              |                               | 0              |
| `answer_too_short`       | D1  | Answer under 150 characters                                                  | `ANSWER_MIN_CHARS`            | 1              |
| `safety_info_too_short`  | D2  | Under 80 characters (spec example)                                           | `SAFETY_MIN_CHARS`            | 0              |
| `safety_generic_phrase`  | D2  | Generic phrases on their own, see below                                      | `GENERIC_REMAINDER_MIN_CHARS` | 0              |
| `tool_blocklisted`       | D3  | A tool such as "professional-grade" or "trade-only" (spec examples)          |                               | 0              |
| `scope_unflagged_hazard` | D4  | Names gas, panel or refrigerant work without saying to call a professional   |                               | 0              |
| `context_mismatch`       | D5  | Answer shares no content word with `equipment_problem`                       |                               | 0              |
| `tip_too_short`          | D6  | A tip under 40 characters                                                    | `TIP_MIN_CHARS`               | 0              |
| `tip_generic_phrase`     | D6  | Every tip is only generic phrases                                            | `GENERIC_REMAINDER_MIN_CHARS` | 0              |
| `duplicate`              |     | Same normalized question (case, punctuation, spacing ignored) as an earlier item that passed the other checks | | 0              |

Generic phrases ("be careful", "use caution", "stay safe", "good luck") are a deliberate deviation from a literal block-list. They fail only when what remains after cutting them out is under `GENERIC_REMAINDER_MIN_CHARS`. A phrase inside a longer, specific warning passes, because the labels judge D2 on those items. A literal block-list would drop 4 good-looking baseline items and fail the category share.

`pipeline.py gate --run NAME` is free and can be repeated: it overwrites the `gate` field of every record and the report, and changes nothing else. If an item that already has a human label would get a different result, it stops with an error and writes nothing. A failed batch is still saved, then the command prints the reasons and exits with an error status (the run must not be labeled). Step 3 should read `gate_report.json` and refuse a failed batch.

Near-duplicates (G3): word overlap alone cannot tell a repeated question from two questions about the same fixture (measured on the baseline), so it only reports candidate pairs and drops nothing. Pairs of passed items with question overlap of at least `DUPLICATE_CANDIDATE_OVERLAP` (0.3) are listed; the baseline has 4, of which at most 1 looks like a real repeat. An optional later step could have an LLM confirm the candidates and store its verdict.

Expected baseline result: 1 item dropped (`plumbing_repair-11`, a 130-character answer), 59 of 60 pass, plumbing at 11 of 59 = 18.6%.

Not in the spec, so for you to decide later: a plain export of the passed items as the "validated Q&A pairs" deliverable.

## Step 3: human labeling, built in small steps

The spec asks for a CLI that walks the reviewer through items, collects pass/fail on the 6 dimensions, saves each label with its `trace_id`, and labels at least 20 items. Only items that cleared the gate are labeled, and only from a batch that passed the gate. Labels are saved in each record's `human_label` field (the `HumanLabel` model already exists).

| #   | Adds                                                                                              | Check                                                                          | Status |
| --- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ------ |
| L1  | `labeling.py`: the rubric text and a function that asks for the 6 answers                          | Scripted input: valid answers, bad input asked again, quitting midway          | Done |
| L2  | The queue: which items are offered, in which order, and refusal of a batch that is not ready       | Failed batch, missing report and ungated records refused; order stays balanced | Done |
| L3  | Saving one label into its record (safe rewrite), and re-labeling only on request                   | Crash leaves the file intact; a label is never overwritten by accident         | Done |
| L4  | `pipeline.py label --run NAME`: shows an item, asks, confirms, saves each label at once            | Scripted session; stop and continue later; ends at the target                  | Done |
| L5  | `show` counts labels; `export-labels` writes `data/<run>/human_labels.json`                       | Export matches the spec's record shape                                         | Done |
| L6  | `gate` refuses to change the result of an item that has a human label                              | Re-gate unchanged: runs. A labeled item would change: error, files untouched   | Done |

Design:

- The labeler sees the category and the 7 fields only. Not the gate result, the prompt variant or any judge label.
- The rubric text is the spec's table plus the two rules in Decisions, kept in `labeling.py`. It stays separate from the judge prompts, which will change during calibration while the human rubric must not.
- Items are offered in a fixed shuffled order, one category after another in turn. Stopping at any point leaves the labels spread over the categories. The seed is a setting.
- Labels are saved one at a time, so stopping loses nothing. An item with a label is skipped unless you ask to redo it.
- Settings in `config.py`: `HUMAN_LABEL_TARGET`, `MIN_HUMAN_LABELS` and the order seed.
- Decided (not in the spec):
  - Label 30 items, 6 per category (`HUMAN_LABEL_TARGET`). The spec's minimum of 20 is `MIN_HUMAN_LABELS`.
  - Re-running the gate on a run with human labels stops with an error, and writes nothing, if the result of a labeled item would change. Otherwise it runs as usual (step L6).
  - The labels are exported to a JSON file in this step (L5), in the spec's record shape.

## Step 4: LLM judge, built in small steps

The spec asks for an independent judge (a prompt different from the generator's, a lower temperature, structured output through Instructor) that scores the same 6 dimensions for every item that cleared the gate. Labels go in each record's `llm_labels`, one per judge prompt version, and are exported as JSON. The models `JudgeScores` and `JudgeLabel` already exist.

| #   | Adds                                                                                          | Check                                                                              | Status |
| --- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- | ------ |
| J1  | `prompts.py`: `judge_v1` template and `build_judge_messages`; `config.py`: delay setting      | The message holds the category and 7 fields only; unknown version refused         | Done |
| J2  | `judge.py`: one judge call that returns `JudgeScores`, with the same failure handling as Step 1 | Fake API: valid, valid after a retry, never valid, API failure; temperature is 0.0 | Done |
| J3  | `judge_run`: judge the gated items, save each label as it arrives, resume by running again    | Fake API: stop on failure and resume; no item judged twice; other fields untouched | Done |
| J4  | `pipeline.py judge --run NAME --version V [--limit N]`; `show` counts judge labels            | Scripted run; failed batch refused; clean errors                                   | Done |
| J5  | `export-judge-labels`: the labels of one version to `data/<run>/judge_labels_<version>.json`   | Matches the spec's record shape, plus version and model                            | Done |
| J6  | Real run on the baseline, after you have labeled your 30 items: 3 items first, then the rest   | You read the judge's reasoning on a few items; 59 labels, one per gated item       |        |

Design:

- One call per item returns the reasoning first, then the six scores, at `JUDGE_TEMPERATURE` (0.0) with `JUDGE_MODEL`. Code checks that this is lower than the generator's temperature before any call.
- The judge sees what the human sees: the category and the 7 fields. Not the gate result, the prompt variant or the ids.
- Only items that passed the gate, from a batch that passed. All of them, not only the 30 you label.
- `judge_v1` is a frozen copy of the human rubric wording, with the same rules (D1 on the `answer` alone, wrong instructions fail D1, unsure means 0). A later change to the human rubric cannot change `judge_v1`. Phase A (Step 6) adds `judge_v2` and so on. A version that has been run is never edited.
- A run skips items that already have a label for that version, so a stopped run continues by running the command again. An API failure stops the run, as in Step 1.
- Each label is saved as it arrives: the file is read again, that one label is added, and the file is replaced safely. A labeling session open at the same time is not overwritten.
- A short pause between calls (`JUDGE_DELAY_SECONDS`) follows the spec's advice on rate limiting.
- `--limit N` judges only the first N items, for a cheap check before the full run.
- Measured once, on one item (`baseline-general_home_repair-01`, not one of the 30 to label): 1367 tokens in, 1186 out, $0.0055. That is about 14 times the cost of generating one item ($0.0004), so a full run of 59 items would cost roughly $0.32. J6 checks this on 3 items before the full run.
- Agreement with your labels is computed in Step 5, not here.
- The judge run prints only item ids, never scores or reasoning, so nothing you see can bias your labels. Run the real judge (J6) after you have labeled your 30 items, and do not open judge labels (`show --id`, the export) before that.

Decided:

- `judge_v1` uses the human rubric wording, as a frozen copy.
- A reply that never becomes valid scores: the item gets no label, is listed at the end, and is tried again on the next run.
- `generate.py`'s `_ask_llm` gets keyword arguments for the model, the temperature and the response model (defaults unchanged), so the judge reuses its retry and failure logic. The Step 1 test suites are the check.

## Step 5: analysis and charts, built in small steps

The spec asks for segment-level metrics (per-dimension pass rate for the human labels and the judge, human/judge agreement per dimension, overall pass rate) for the overall set, each category and each prompt variant, and five charts as PNG in `visualizations/`. Steps R1 to R7 can be built and tested with fake labels in a temporary folder. Only R8 needs your 30 human labels and the real judge run (J6).

| #   | Adds                                                                                                            | Check                                                                          | Status |
| --- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------ | ------ |
| R1  | `models.py`: the metric shapes (`PassStat`, `AgreementStat`, `SegmentMetrics`, `AnalysisReport`); `config.py`: the spec targets | A shape with more passes than items is refused                                 | Done   |
| R2  | `analysis.py`: pass rates, agreement and 2x2 counts per segment                                                 | A tiny example worked out by hand matches exactly                              | Done   |
| R3  | `analyze_run`: load, guard, compute, write `data/<run>/metrics_<version>.json`                                  | Fake run: each guard fires, the file reloads unchanged                         |        |
| R4  | `pipeline.py analyze --run NAME --version V`: prints a compact table (free)                                     | Scripted run, clean errors, the number of items shown in every cell            |        |
| R5  | `charts.py`: pass-rate bars and agreement bars, with target lines                                               | PNGs written from fake data, and looked at                                     |        |
| R6  | Segment heatmap and generated-vs-benchmark distribution chart                                                   | Same check; the distribution uses the real baseline gate report                |        |
| R7  | Before/after paired bars, built from two reports                                                                | Fake two-run data. Real data arrives in Step 6                                 |        |
| R8  | Real run on the baseline, after your 30 labels and J6                                                           | Metrics and charts reviewed together                                           |        |

Design:

- `analysis.py` only computes (no plotting, no files). `charts.py` only draws. `analyze_run` does the file access. Inner functions raise, the command presents the message.
- Data shapes live in `models.py`. The report is written to `data/<run>/metrics_<version>.json`, one file per judge version, so Phase A runs stay comparable.
- Segments: overall, each category, each prompt variant. Difficulty is skipped, because there is no such field (the spec calls it optional).
- What is counted:
  - Judge pass rate: every gated item with a label of that version (59 for the baseline).
  - Human pass rate: only the human-labeled items (about 30).
  - Agreement: items that have both labels, the same rule as `TraceRecord.agreement`.
  - Overall pass rate: all six dimensions pass.
  - Every cell carries its number of items. Per-category human cells have about 6 items, so small samples are marked.
  - Next to the human rate, the judge rate on the same labeled items is also given, so the two are comparable.
- 2x2 counts per dimension: judge pass or fail against human pass or fail. Raw agreement hides the direction of the error (a judge that always passes scores high when most items pass). The counts show whether the judge is too strict or too lenient, which tells Phase A which way to change the prompt. Counting only, no kappa.
- Targets from the spec go in `config.py`: D1 85%, D2 90%, D3 95%, D4 95%, D5 90%, D6 85%, overall 80%, agreement 80%. Charts draw them as reference lines.
- Benchmark counts come from `BENCHMARK_ITEMS_PER_CATEGORY` (1000 per category), so no network is needed.
- Charts use matplotlib only (seaborn and pandas are installed but not needed). Rates use a sequential colour scale, agreement a diverging one centred on 80%. Every chart has a title, labelled axes and readable font sizes.
- Chart functions take one or more reports, so "before and after" is two reports: baseline against corrected (Phase B), judge v1 against v2 (Phase A).
- Guards, all with clear errors: the batch must have passed the gate; at least `MIN_HUMAN_LABELS` human labels; judge labels of that version must exist; gated items without a judge label are reported, never skipped silently.
- The analysis shows the judge's scores, so it is run only after you have finished your human labels, like the judge export.

Decided:

- The 2x2 counts are included.
- Judge and human rates keep their own item sets and are shown with their numbers of items.
