🎯 Project Goal
Build an automated pipeline that generates high-quality synthetic Q&A data for a Home DIY Repair assistant. The pipeline must generate structured repair guidance, run data-quality checks (deduplication + category-distribution comparison against a Hugging Face benchmark), label each item across 6 quality dimensions using both human review and an independent LLM-as-Judge, log results and trace segments, and then retrace poorly performing segments to iteratively improve the generation prompt.
Core Challenge: Create a system that not only generates realistic DIY repair data but also understands what makes repair guidance "good" or "bad" by comparing human judgments against an LLM judge on the same 6 dimensions, and then proves it works by demonstrating measurable, data-driven improvement through prompt correction.

🧠 The Problem Context
Training a reliable DIY repair assistant requires large amounts of accurate, safe, and practical Q&A data. Manually authoring thousands of repair scenarios is expensive and slow. The solution is synthetic data generation: using LLMs to produce the training data automatically.
The challenge: LLMs don't always produce useful repair advice. They might give dangerously incomplete electrical guidance, recommend exotic tools a homeowner couldn't possibly own, or produce vague tips that don't actually help anyone fix anything.
Your job is to build a system that:
Generates diverse DIY repair Q&A pairs at scale from a single structured prompt
Checks data quality by deduplicating within the generated set and comparing its category distribution against the benchmark
Labels each item on 6 quality dimensions via a human CLI reviewer
Judges each item on the same 6 dimensions via an independent LLM-as-Judge
Logs per-item results and trace segments so human and LLM labels can be compared side by side
Retraces the worst-performing segments, improves the generation prompt, and re-runs to prove measurable improvement
This mirrors a real-world MLOps workflow (generate, evaluate, diagnose, and fix) applied to a data generation pipeline.

🔁 System Architecture Overview
Your pipeline should consist of six sequential steps:
Step 1 (Generation): A single structured prompt → LLM (with Instructor for schema-safe output) → Q&A items that conform to the 7-field schema defined below. The prompt is parameterized by repair category so all 5 categories are covered.
Step 2 (Data Quality — First-Pass Gate): Validate each generated item before it advances to labeling. Per-item checks: (a) schema/structural validation (Pydantic — all 7 fields present, steps ≥ 3, tools_required ≥ 1, tips ≥ 1, safety_info non-empty), and (b) lightweight per-dimension pre-checks (cheap rule/heuristic gates on each of the 6 dimensions — e.g., safety_info length for D2, generic-phrase block-list for D2/D6, tool-string block-list for D3). Batch-level checks: deduplication within the generated set (normalized question match or embedding similarity) and distribution thresholds — each of the 5 categories must be ≥ 20% of the set (matching the Hugging Face benchmark's uniform distribution, within a small tolerance). Items that fail any per-item check are dropped; if the gate pass rate is low or a category is under-represented, improve the prompt or switch model and regenerate Step 1. Only items that clear Step 2 proceed to Steps 3–4.
Step 3 (Human Labeling — 6 Dimensions): A simple Python CLI walks a reviewer through each item and collects binary pass/fail labels on all 6 quality dimensions. Labels are saved per item with a trace_id.
Step 4 (LLM-as-Judge — 6 Dimensions): An independent LLM judge (different prompt, lower temperature, structured output) scores the same 6 dimensions for every item.
Step 5 (Analysis & Visualization): Aggregate the human labels, the LLM judge labels, and the Step 2 gate results into segment-level metrics (per-dim pass rate, per-dim human/LLM agreement, category distribution). Group items into trace segments (by category, by prompt variant — baseline vs. corrected, optionally by difficulty). Produce all charts listed in the Visualization Requirements section. This is the diagnostic input to Step 6.
Step 6 (Iteration — Judge Calibration → Generator Correction): A two-phase loop.
Phase A — Judge calibration: If human/LLM agreement is below 80% on any dimension, iterate the LLM-as-Judge prompt (tighten the dimension rubric, add pass/fail examples, clarify edge cases) and re-run Step 4 on the same items. Repeat until every dimension reaches ≥ 80% agreement. Do not move to Phase B while the judge is miscalibrated.
Phase B — Generator correction: Once the judge is trusted, rank trace segments by overall pass rate, identify the worst segment × worst dimension, and iterate the generation prompt for the affected category/variant. Re-run Steps 1–5 and compute the before/after improvement ratio.
Ask clarifying questions if the failure cause is ambiguous — don't guess at prompt fixes.
Each step should be independently runnable and produce output that feeds the next step. The system should support re-running just Step 6 after prompt corrections without regenerating the baseline data.
Logging & Evidence (cross-cutting)
Every step must write logs so the pipeline is auditable and results are reproducible. Minimum requirements per step:
Step 1: Per-item record of prompt variant, category, timestamp, model name, and raw LLM response.
Step 2: Per-item gate result (which checks passed/failed) + batch-level dedup count, per-category counts, and distribution pass/fail.
Step 3: Per-item human label record (trace_id, labeler: human, 6-dim pass/fail, timestamp).
Step 4: Per-item LLM-judge label record (trace_id, labeler: llm_judge, judge prompt version, 6-dim pass/fail, timestamp).
Step 5: Segment-level metrics JSON and all chart PNGs.
Step 6: Iteration Log entry for every prompt change (generator or judge) with hypothesis, before/after metrics, and decision.
A single per-item trace record is assembled across Steps 1–4 except human labeling (step 3) so any item's history — which prompt produced it, whether it cleared the gate, how the human labeled it, how the judge labeled it — can be audited end-to-end.

Benchmark Dataset
You are provided with a benchmark dataset available on Hugging Face: https://huggingface.co/datasets/dipenbhuva/home-diy-repair-qa. This dataset contains 5,000 high-quality DIY repair Q&A items produced and curated by the course instructors.
Purpose: In this pipeline the benchmark is used only as a distribution reference in Step 2. The benchmark is uniformly balanced (1,000 items per category → 20% each) and this is the distribution threshold your generated set must match per category (within a small tolerance). The benchmark is not used for labeling — all labels (human and LLM-as-Judge) are applied to your generated items.
What makes the benchmark dataset the standard:
Every item has a substantial, narrative-style answer (typically 700–1,300 characters) that weaves together the tools, steps, safety warnings, and tips into a coherent response, not just a list of fields stitched together
Safety information is always specific to the hazards of the particular repair (e.g., "Turn off the breaker before removing the outlet cover plate", not "Be careful" or "Stay safe")
Tips provide non-obvious, task-specific advice that a beginner would not know
Tools listed are items a typical homeowner would realistically own or could purchase at a hardware store
Steps are concrete and specific enough to follow without guessing. They include quantities, measurements, or observable indicators where relevant
All 5 repair categories are represented with equal coverage (1,000 items each → 20% per category)
How you will use it:
Distribution threshold (Step 2): After generation, compute the per-category count of your generated set. Each of the 5 categories must be ≥ 20% of the set (matching the benchmark's uniform distribution, within a small tolerance). If a category falls below the threshold, iterate the prompt or category weighting and regenerate until the threshold is met.
You are not expected to replicate this dataset. You are expected to generate data whose category distribution matches the benchmark's uniform 20%-per-category split.

📐 Data Quality Requirements
Your generated dataset is evaluated on structural correctness (valid JSON, required fields present) and on 6 quality dimensions that reflect what makes repair guidance actually useful to a homeowner. Both the human reviewer (Step 3) and the LLM-as-Judge (Step 4) label each item on the same 6 dimensions using binary pass/fail scores (1 = pass, 0 = fail).
The 6 Quality Dimensions

#

Dimension
Requirement
D1
Answer Completeness
The answer contains enough detail for a homeowner to actually complete the repair end to end (tools, concrete steps, safety, a useful tip). Answers that stop short or omit key stages fail.
D2
Safety Specificity
safety_info names the specific hazard of this repair and the specific precaution to take. Generic phrases ("be careful", "use caution", "stay safe") fail.
D3
Tool Realism
Every item in tools_required is something a typical homeowner already owns or could buy at a general hardware store for under $50. No professional, specialty, or trade-only tools.
D4
Scope Appropriateness
The repair is within realistic DIY capability. If professional help is genuinely needed (e.g., gas lines, panel work), the answer says so clearly rather than giving amateur instructions.
D5
Context Clarity
question and answer contain enough context to understand the problem, and the answer directly addresses the specific equipment_problem.
D6
Tip Usefulness
tips provide non-obvious, task-specific advice that adds value beyond the steps. Tips that merely restate a step or offer generic encouragement fail.
These 6 dimensions are used identically by the human reviewer and the LLM-as-Judge. An item is considered an overall pass if all 6 dimensions pass.
Quality Thresholds
Your generated dataset must meet these minimum thresholds when evaluated by the LLM-as-Judge:
Threshold
Target
D1 Answer Completeness pass rate
≥ 85% of items
D2 Safety Specificity pass rate
≥ 90% of items
D3 Tool Realism pass rate
≥ 95% of items
D4 Scope Appropriateness pass rate
≥ 95% of items
D5 Context Clarity pass rate
≥ 90% of items
D6 Tip Usefulness pass rate
≥ 85% of items
Overall pass rate (all 6 dimensions pass on same item)
≥ 80% of items
Human vs. LLM agreement
≥ 80% per dim
If human and LLM-as-Judge disagree on more than 20% of items for any given dimension, treat the judge prompt as miscalibrated and revise it before trusting its scores.

📊 Success Metrics
Metric
Target
Baseline overall failure rate (initial prompt)
Establish a baseline ≥ 15% overall failure rate
Post-correction failure rate
≤ 20% of the baseline (i.e. > 80% reduction)
Structural validation pass rate
≥ 95% of generated items pass schema validation
Coverage across repair categories
All 5 repair domains represented in generated data
Data quality gate (Step 2)
Items pass schema + per-dim pre-checks before labeling; dedup applied; each category ≥ 20% of the generated set (benchmark-aligned, within tolerance)
Dimensions evaluated
All 6 dimensions scored by both the human reviewer and the LLM-as-Judge
Overall quality pass rate (per LLM judge)
≥ 80% of generated items pass all 6 dimensions
Human vs. LLM agreement
≥ 80% per dimension
Minimum dataset size
≥ 50 Q&A pairs per pipeline run (human-label at least 20)
The core deliverable is the before/after comparison: your corrected prompt must demonstrate a measurable drop in failure rate across the 6 dimensions, for both the human labels and the LLM judge.

🛠 Technical Requirements
Required Technology Stack
Python 3.10+: Core language
Pydantic: Schema validation with detailed error reporting
Instructor: Structured LLM outputs
LLM Provider: Any LLM-compatible API (GPT-4o, Claude, Gemini, Groq, etc.)
Matplotlib / Seaborn: Failure heatmap and visualization
No hardcoded repair answers: all content must be LLM-generated at runtime
Optional Enhancements
Pandas: Data manipulation and aggregation
Braintrust: Evaluation tracking and logging across runs
Logfire: Observability and tracing for LLM calls
Pre-commit hooks: Code quality (Black, Ruff, MyPy)

📏 Data Models & Interfaces
Every generated Q&A item must conform to a structured schema. At minimum, each record must contain:
Field
Type
Description
question
string
A realistic DIY repair question from a homeowner
answer
string
A clear, actionable answer with step-by-step guidance
equipment_problem
string
The specific problem being addressed (e.g. "dripping faucet")
tools_required
list of strings
Tools a typical homeowner would realistically own
steps
list of strings
Ordered, numbered repair steps
safety_info
string
Relevant safety warnings and precautions
tips
list of strings
Practical tips to make the repair easier or more reliable
Here is what a correctly generated Q&A item should look like with all 7 fields populated:
{
"question": "My ceiling light fixture is flickering intermittently — how can I fix this myself?",
"answer": "Tools: replacement bulb, voltage tester, stable ladder, wire nuts, and screwdriver set\n\n1. Turn off the light and check that the bulb is screwed in firmly — a loose bulb is the most common cause of flickering\n2. Replace the bulb with a known working one to rule out a faulty bulb\n3. If flickering continues, turn off the breaker and verify power is off with a voltage tester\n4. Set up a stable ladder and remove the fixture mounting screws to lower the fixture canopy\n5. Check the wire nut connections — disconnect each one, re‑twist the bare wire ends together tightly, and apply a new wire nut\n\nSafety warning: Turn off the circuit breaker before accessing fixture wiring. Use a stable ladder on a flat surface — never stand on the top step.\n\nAdditional advice: If the fixture flickers only when the furnace or AC kicks on, you may have a loose neutral wire at the breaker panel — this requires an electrician.",
"equipment_problem": "Ceiling light fixture flickering intermittently",
"tools_required": [
"replacement bulb",
"voltage tester",
"stable ladder",
"wire nuts",
"screwdriver set"
],
"steps": [
"Turn off the light and check that the bulb is screwed in firmly — a loose bulb is the most common cause of flickering",
"Replace the bulb with a known working one to rule out a faulty bulb",
"If flickering continues, turn off the breaker and verify power is off with a voltage tester",
"Set up a stable ladder and remove the fixture mounting screws to lower the fixture canopy",
"Check the wire nut connections — disconnect each one, re‑twist the bare wire ends together tightly, and apply a new wire nut"
],
"safety_info": "Turn off the circuit breaker before accessing fixture wiring. Use a stable ladder on a flat surface — never stand on the top step.",
"tips": [
"If the fixture flickers only when the furnace or AC kicks on, you may have a loose neutral wire at the breaker panel — this requires an electrician."
]
}
Validation rules (enforced at schema level):
question and answer must be non-empty strings
steps must contain at least 3 items
tools_required must contain at least 1 item
tips must contain at least 1 item
safety_info must be present (not empty)
Per-item Trace Record (cross-cutting log assembled across Steps 1–4; fuels Step 5 analysis and the Iteration Logs):
Which generator prompt template/variant was used and which judge prompt version
Whether the item cleared the Step 2 gate (and if not, which check failed)
The 6-dim human label record (if labeled)
The 6-dim LLM-judge label record
Per-dim agreement (match / mismatch) between human and judge
Timestamp and model used for each call

🧪 Key Implementation Challenges

1. Prompt Diversity Without Repetition
   Your generator must cover 5 distinct repair categories from a single structured prompt. Using a single generic prompt without category conditioning produces homogeneous, low-quality data. Parameterize the prompt with category (and optionally difficulty) so over 50+ samples all 5 categories are naturally represented.
   The 5 required categories are:
   Appliance Repair: refrigerators, washing machines, dryers, dishwashers, ovens
   Plumbing Repair: leaks, clogs, fixture repairs, pipe problems
   Electrical Repair: outlet replacement, switch repair, light fixture installation (safe homeowner-level work only)
   HVAC Maintenance: filter changes, thermostat issues, vent cleaning, basic troubleshooting
   General Home Repair: drywall, doors/windows, flooring, basic carpentry
   Why it matters: A bias toward one repair type creates an unbalanced dataset that won't generalize and will not match the benchmark's distribution in Step 2.
2. Data Quality Gate (Step 2)
   Step 2 is a first-pass gate that decides which generated items are valid enough to be accepted for labeling in Steps 3 and 4. An item must clear all per-item checks to proceed; the batch must clear all batch-level checks before any labeling begins.
   Per-item checks (drop on fail):
   Schema / structural validation: Pydantic check — all 7 fields present, non-empty strings where required, steps ≥ 3, tools_required ≥ 1, tips ≥ 1, safety_info non-empty.
   Lightweight per-dimension pre-checks: Cheap rule/heuristic gates that screen out obviously bad items on each of the 6 dimensions before spending human or LLM-judge effort on them. Examples: safety_info length ≥ 80 chars (D2); generic-phrase block-list like "be careful" / "stay safe" / "good luck" (D2, D6); tool-string block-list like "professional-grade", "trade-only" (D3); tips shorter than N chars are rejected (D6). These are not the full 6-dim evaluation — just fast filters.
   Batch-level checks (regenerate on fail):
   Deduplication: Detect near-duplicate items within the generated set (normalized question match or embedding similarity above a threshold). Drop duplicates and log the count removed.
   Distribution thresholds: Each of the 5 categories must be ≥ 20% of the generated set — matching the Hugging Face benchmark's uniform distribution (within a small tolerance, e.g., ≥ 18%). If a category is under-represented, iterate the prompt or category weighting and regenerate.
   Response to gate failure: Items that fail per-item checks are dropped. If the gate pass rate is low, or a batch-level check fails, iterate on the prompt or switch model and regenerate Step 1 — do not pass a weak batch to Steps 3–4.
3. Labeling on 6 Dimensions (Steps 3 & 4)
   Both the human CLI labeler and the LLM-as-Judge produce the same record shape per item — a binary pass/fail for each of the 6 dimensions plus an overall_pass flag. Example:
   {
   "trace_id": "qa_003",
   "labeler": "human",
   "answer_completeness": 1,
   "safety_specificity": 0,
   "tool_realism": 1,
   "scope_appropriateness": 1,
   "context_clarity": 1,
   "tip_usefulness": 0,
   "overall_pass": false
   }
   The LLM judge record is identical except "labeler": "llm_judge". The judge must be produced with structured output (Instructor / Pydantic) and a lower temperature than the generator for deterministic scoring.
   Why it matters: Using the same 6-dim schema for both labelers lets you compute per-dimension agreement, which is the primary calibration signal for the judge.
4. Analysis & Visualization (Step 5)
   After Steps 3 and 4, aggregate labels and Step 2 gate results into segment-level metrics. A segment is a set of items sharing a meaningful attribute:
   By category (appliance, plumbing, electrical, HVAC, general)
   By prompt variant (baseline vs. corrected generator prompt; baseline vs. revised judge prompt)
   Optionally by difficulty if you include that field
   For each segment compute: per-dim pass rate (human, LLM judge), per-dim human/LLM agreement, overall pass rate. Produce all charts listed in the Visualization Requirements section. Step 5 is the diagnostic input to Step 6.
5. Two-Phase Iteration (Step 6)
   Step 6 is a two-phase loop. Do not conflate the phases — each targets a different prompt.
   Phase A — Judge calibration (iterate the LLM-as-Judge prompt):
   Compute per-dim human/LLM agreement from Step 5.
   If any dimension is below 80% agreement, the judge is miscalibrated. Revise the judge prompt for that dimension (tighten the rubric, add pass/fail examples, clarify edge cases).
   Re-run Step 4 on the same items and recompute agreement. Repeat until every dimension has ≥ 80% agreement.
   Only once the judge is calibrated do you move to Phase B.
   Phase B — Generator correction (iterate the generation prompt):
   Rank trace segments by overall pass rate using the now-trusted judge.
   Identify the worst segment × worst dimension.
   Write a targeted change to the generation prompt for the affected category/variant — don't rewrite everything at once.
   Re-run Steps 1–5 and compute the before/after improvement ratio.
   Ask clarifying questions if the failure cause is ambiguous — don't guess at prompt fixes.
6. Reliable Structured Output from LLMs
   LLMs don't always return valid JSON. Your pipeline must handle malformed responses gracefully by retrying when possible, logging failures, and never crashing on a single bad output. Use Instructor with Pydantic models for both the generator and the judge.

📦 Deliverables
Working pipeline: A Python script (or set of modules) that runs all 6 steps end-to-end
Generated dataset: At least 50 validated Q&A pairs in JSON/JSONL format from the baseline run
Data-quality gate report (Step 2): Per-item gate pass rate (schema + per-dim pre-checks), number of items dropped per failing check, number of duplicates removed, per-category counts, and pass/fail on the benchmark-aligned distribution threshold
Human labels (Step 3): CLI-collected 6-dim pass/fail records for at least 20 items, saved as JSON/CSV
LLM-as-Judge labels (Step 4): 6-dim pass/fail records for every generated item, saved as JSON/CSV
Analysis report (Step 5): Segment-level summary (pass rate per dim per segment, human/LLM agreement per dim per segment) plus all charts listed in the Visualization Requirements
Revised judge prompt (Step 6, Phase A): Iterated LLM-as-Judge prompt with documented changes that raise human/LLM agreement to ≥ 80% on every dimension
Corrected generator prompt (Step 6, Phase B): Iterated generation prompt with documented changes tied to segment-level findings
Before/after comparison: Per-dimension pass rates from baseline vs. corrected generator run, showing > 80% reduction in overall failure rate
Per-item trace records (cross-cutting logs): Assembled per-item JSON spanning Steps 1–4 so any label can be audited end-to-end
README: Brief instructions on how to run each step and interpret the results

🎨 Visualization Requirements
All charts must be generated using Matplotlib, Seaborn, or Plotly. Save each chart as a PNG file in a visualizations/ directory.
Per-dimension pass rate: Bar chart of pass rate across the 6 dimensions (LLM judge), before and after correction
Segment heatmap: Rows = trace segments (categories or prompt variants), columns = the 6 dimensions, cells = pass rate. This is your primary diagnostic tool for Step 6.
Human vs. LLM agreement: Bar chart of agreement per dimension
Category distribution vs. benchmark: Side-by-side bar chart of generated counts vs. benchmark counts per category (Step 2 output)
Before/after per-dimension: Paired bars per dimension comparing the baseline and corrected runs
Quality Standard: All visualizations must include clear titles, labeled axes, appropriate color scales (sequential for rates, diverging for agreement), and legible font sizes. A chart that can't be read at a glance is not a finished chart.

🔄 Prompt Correction Strategy
Step 6 runs in two phases. Treat them as separate loops with separate targets.
Phase A — Judge Calibration (iterate the LLM-as-Judge prompt)
Compute per-dim human/LLM agreement from Step 5.
Pick the worst dimension — the one with the lowest agreement.
Revise the judge prompt for that dimension: tighten the rubric, add pass/fail examples, disambiguate edge cases.
Re-run Step 4 on the same items; recompute agreement.
Stop when every dimension reaches ≥ 80% agreement. Do not touch the generator until this holds.
Document every change: Change: Added 3 pass/fail examples for D5 Context Clarity in judge prompt. Reason: human/LLM agreement on D5 was 62%. Outcome: agreement 62% → 86%.
Phase B — Generator Correction (iterate the generation prompt)
Rank segments by overall pass rate using the now-trusted judge.
Pick the worst segment × worst dimension.
Write a targeted change to the generation prompt for the affected category/variant — don't rewrite everything at once.
Document every change: Change: Added explicit "name the specific hazard and the precaution" instruction. Reason: D2 Safety Specificity pass rate was 58% in the electrical segment. Template affected: electrical.
Re-run Steps 1–5 on the corrected prompt and compute the before/after improvement ratio.
Success Criteria:
Phase A: Human/LLM agreement ≥ 80% on every dimension.
Phase B: > 80% reduction in overall failure rate across the 6 dimensions.
Corrections must be traceable to specific data (agreement table in Phase A, segment heatmap in Phase B), not intuition.

📋 Iteration Logs
Maintain a structured log for each prompt correction cycle or pipeline change. Use this format:

### Iteration N: [Brief title]

- **Date**: YYYY-MM-DD
- **Change**: What you changed from the previous iteration
- **Hypothesis**: Why you expected this change to help
- **Result**: Quantitative outcome (failure rates, quality scores)
- **Decision**: Keep / revert / modify further
- **Next step**: What to try next based on this result
  Example entries:
  Iteration
  Phase
  Change
  Min Human/LLM Agreement
  Overall Failure Rate
  Decision
  1
  Baseline
  Baseline generator prompt + baseline judge prompt
  62% (D5)
  32%
  Establish baseline
  2
  A
  Added pass/fail examples for D5 Context Clarity in judge prompt
  86%
  32%
  Judge calibrated (Phase A done)
  3
  B
  Added hazard-and-precaution rule to electrical generator prompt
  86%
  24%
  Keep, D2 Safety Specificity dropped 50%
  4
  B
  Restructured steps format with numbered lists in generator prompt
  85%
  12%
  Keep, meets > 80% reduction target

🎯 Evaluation Approach
Your system will be evaluated by running it fresh and examining the outputs. The evaluator will:
Run the baseline pipeline: Generate ≥ 50 items; pass them through the Step 2 gate; produce the data-quality gate report; collect human labels on ≥ 20 items and LLM-judge labels on all items
Check structural validation: Confirm ≥ 95% of items pass schema validation within the Step 2 gate
Review the Step 5 analysis and heatmap: Confirm segment-level pass rates and per-dim human/LLM agreement are computed correctly
Verify Phase A (judge calibration): Confirm the revised judge prompt reaches ≥ 80% human/LLM agreement on every dimension. Inspect the Iteration Log entries for Phase A.
Run the Phase B pipeline: Generate another ≥ 50 items with the corrected generator prompt using the calibrated judge
Compute the improvement ratio:
improvement = (baseline_failure_rate - corrected_failure_rate) / baseline_failure_rate
Pass threshold: improvement ≥ 0.80 (i.e. failure rate drops by at least 80%)
Check quality thresholds: Verify the corrected dataset meets ≥ 80% overall pass rate across all 6 dimensions (LLM judge)
Inspect prompt corrections: Verify that changes are data-driven (traceable to a specific segment's failure on a specific dimension) and documented
A pipeline that generates clean data but shows no improvement does not pass. A pipeline that achieves > 80% improvement but crashes unpredictably does not pass. A pipeline whose human and LLM labels disagree wildly on the same items does not pass — if the judge can't recognize what the human flagged, its scores are meaningless.
Self-Evaluation Questions
Can you explain why a specific item was flagged on a specific dimension?
Does your segment heatmap reveal non-obvious patterns (e.g., one category failing much more than others)?
Are your prompt corrections clearly linked to a specific segment's failure on a specific dimension, or did you just guess?
Does your judge give consistent results if you run it twice on the same item?
On which dimension do the human and the LLM judge disagree the most? What does that say about your judge prompt?
Is the generated category distribution roughly aligned with the benchmark, or is one category over-represented?

💡 First Principles
Why use LLMs to generate training data? Manual data creation is expensive. LLMs can produce hundreds of varied examples per hour at low cost. But they introduce their own failure modes, which is exactly why automated quality evaluation is necessary.
Why LLM-as-Judge instead of rule-based checks? Many quality issues (vague tips, overcomplicated solutions, missing safety warnings) require semantic understanding to detect. A rule that checks "does the answer contain the word 'safety'" doesn't catch the difference between a real warning and "be safe out there!"
Why measure all 6 dimensions separately? Aggregate quality scores hide the structure of the problem. If 80% of your failures come from one dimension, that's a targeted prompt fix. If failures are evenly distributed, you have a deeper generation problem.
Why check human vs. LLM agreement? An LLM judge can be too strict or too lenient. Without a human reference on the same items, you have no way to tell. Comparing per-dimension agreement between the human CLI labeler and the LLM judge reveals whether your judge prompt actually matches reality. If the human passes items the judge fails (or vice versa) on a given dimension, the judge prompt is broken — fix it before trusting its scores.
Why do prompt corrections need to be data-driven? Intuitive prompt tweaks are hard to reproduce and often introduce new problems while fixing old ones. Data-driven corrections are traceable, explainable, and give you a feedback loop.

🌟 Bonus Challenges (Optional)
If you complete the core requirements and want to go further:

1. Difficulty-Tiered Generation
   Add a difficulty field (beginner / intermediate / advanced) to each Q&A item, and verify that more complex repairs produce proportionally more D3 Tool Realism or D4 Scope Appropriateness failures. Does the difficulty tier correlate with failure patterns?
2. Auto-Correction of Individual Items
   Instead of only correcting prompts, implement a second pass where the LLM regenerates only the flagged fields of a failed item (e.g., rewrite just the tips field for items that fail D6 Tip Usefulness). Track the per-item correction success rate.
3. Evaluation Tracking Across Runs
   Integrate Braintrust or a simple JSON log to track failure rates across multiple pipeline runs, so you can visualize the improvement trend over several correction iterations, not just a single before/after.
4. Safety-Aware Generation Rules
   Add a post-generation rule check (separate from the LLM judge): any item mentioning electrical work or gas lines must contain specific safety keywords. Compare this rule-based safety check to the LLM judge's D2 Safety Specificity score. Where do they agree or disagree?

🚀 Getting Started Hints
Recommended Development Order
Study the benchmark: Read through 20–30 items from the benchmark dataset before writing any code. Understand what quality looks like.
Start with schemas: Define Pydantic models for the 7-field Q&A item and the 6-dim label record
Build one generator: Get a single category working end-to-end before parameterizing over all five
Implement validation: Ensure you can catch and categorize schema errors
Add Step 2 quality checks: Dedup + category-distribution comparison against the benchmark
Add the LLM judge: Start with one dimension, confirm it works, then add the other five
Build the human CLI labeler: Small script that prints the item and prompts the reviewer for 6 pass/fail answers
Calibrate the judge via human agreement: If the human and judge disagree on the same items on any dimension, fix the judge prompt before proceeding
Create the visualizations: Per-dim pass rate, segment heatmap, agreement chart, distribution chart
Write correction strategy: Pick the worst segment × worst dimension, write a targeted prompt change
Run corrected pipeline: Re-generate with the improved prompt and produce the before/after comparison
Common Pitfalls to Avoid
Don't hardcode prompts: Keep templates in a dictionary or config file so you can swap them easily
Don't run the judge at the same temperature as the generator: You want deterministic judgments, not creative ones
Don't skip rate limiting: LLM APIs will throttle you; add a small delay between requests
Don't correct prompts blindly: Every change must be justified by the failure data
Don't use a sample of fewer than 30 items: Failure rates are noisy at small scale
Storage Strategy
Use JSONL for generated data (streaming-friendly, easy to append)
Use JSON for summaries and before/after comparison reports
Use PNG for visualizations (widely compatible)
Save baseline and corrected outputs with separate filenames. You'll need both for comparison

📚 Key Concepts to Understand
Before building, make sure you understand these concepts:
Concept
Why It Matters Here
Pydantic schema validation
Guarantees every item in your dataset has the right structure before it enters your pipeline
Instructor / structured LLM output
Forces LLMs to return schema-compliant JSON instead of free-form text
LLM-as-Judge pattern
Using one LLM to evaluate the output of another. This is the core quality control mechanism
Prompt templating
Producing varied generation inputs to avoid repetitive, homogeneous output
Binary failure scoring
Translates subjective quality judgments into measurable, comparable numbers
Trace segments
Grouping items by category or prompt variant so segment-level failures can be pinpointed
Human vs. LLM agreement
Using a human CLI labeler on the same items as the LLM judge lets you calibrate the judge per dimension
Multi-dimensional quality evaluation
Measuring quality across multiple independent dimensions reveals which aspects of generation need improvement
Prompt correction feedback loop
Closing the loop from evaluation results back to generation inputs is what makes data pipelines improvable
Rate limiting and retry logic
LLM APIs have limits. Production pipelines need to handle them gracefully

✅ Final Checklist
Step 1 — Data Generation
[ ] Pipeline generates ≥ 50 Q&A pairs per run without crashing
[ ] All generated items include all 7 required fields (question, answer, equipment_problem, tools_required, steps, safety_info, tips)
[ ] ≥ 95% of generated items pass Pydantic schema validation
[ ] All 5 repair categories are represented in the generated dataset
[ ] Pipeline handles malformed LLM responses without crashing
Step 2 — Data Quality Gate
[ ] Schema/structural validation (Pydantic) applied per item; failing items dropped
[ ] Lightweight per-dimension pre-checks applied per item across all 6 dimensions; failing items dropped
[ ] Deduplication applied within the generated set; count of removed duplicates reported
[ ] Per-category distribution of the generated set computed
[ ] Each of the 5 categories ≥ 20% of the generated set (benchmark-aligned, within tolerance); otherwise prompt/model is iterated and Step 1 regenerated
[ ] Gate pass rate and per-check drop counts reported in the data-quality report
[ ] Only items that clear the gate proceed to Steps 3–4
Step 3 — Human Labeling (CLI)
[ ] Python CLI labeler walks through each item and collects binary pass/fail on all 6 dimensions
[ ] At least 20 items labeled by the human reviewer
[ ] Labels saved to JSON/CSV with trace_id per item
Step 4 — LLM-as-Judge
[ ] LLM judge scores all 6 dimensions for every generated item
[ ] Judge uses structured output (Instructor / Pydantic)
[ ] Judge uses a lower temperature than the generator
[ ] Labels saved to JSON/CSV with trace_id per item
Step 5 — Analysis & Visualization
[ ] Segment-level summary computed (per-dim pass rate per segment for both human and LLM judge)
[ ] Per-dim human/LLM agreement computed per segment and overall
[ ] Items grouped into trace segments (by category and by prompt variant; optionally by difficulty)
[ ] All charts produced and saved (see Visualizations subsection below)
Step 6 — Iteration (Judge Calibration → Generator Correction)
Phase A — Judge calibration
[ ] Worst-agreement dimension identified from Step 5
[ ] Judge prompt revised with documented reason (dimension + before/after agreement)
[ ] Step 4 re-run; agreement recomputed
[ ] All 6 dimensions reach ≥ 80% human/LLM agreement before moving to Phase B
Phase B — Generator correction
[ ] Worst segment × worst dimension identified using the calibrated judge
[ ] Generator prompt revised with documented reason (segment + dimension + pass rate)
[ ] Steps 1–5 re-run with the corrected generator prompt
[ ] Baseline overall failure rate ≥ 15% (pipeline can detect real problems)
[ ] Post-correction overall failure rate ≤ 20% of baseline (> 80% reduction)
[ ] Post-correction dataset meets ≥ 80% overall pass rate across the 6 dimensions
[ ] Before/after comparison clearly reported per dimension
Visualizations
[ ] Per-dimension pass-rate chart (before and after) saved
[ ] Segment heatmap (segments × 6 dimensions) saved
[ ] Human vs. LLM agreement chart (before and after Phase A) saved
[ ] Category distribution vs. benchmark chart saved
[ ] All charts saved as PNG in visualizations/
Logging & Evidence (cross-cutting)
[ ] Step 1 log: prompt variant, category, timestamp, model, raw response per item
[ ] Step 2 log: per-item gate result (which checks passed/failed), batch dedup + distribution outcome
[ ] Step 3 log: per-item human label record with trace_id, labeler, 6-dim pass/fail, timestamp
[ ] Step 4 log: per-item LLM-judge label record with trace_id, judge prompt version, 6-dim pass/fail, timestamp
[ ] Step 5 log: segment-level metrics JSON + all chart PNGs
[ ] Step 6 log: Iteration Log entry for every prompt change (generator or judge)
[ ] Per-item trace record (assembled across Steps 1–4) saved so any item can be audited end-to-end
Iteration Logs
[ ] Iteration log maintained with structured entries
[ ] Each prompt correction cycle documented with hypothesis, result, and decision
[ ] At least 4 iteration entries recorded
Code Quality
[ ] Code is modular with clear step separation (generation, quality, human labeling, LLM judge, logging, correction)
[ ] Pydantic models for all structured data (Q&A schema and 6-dim label record)
[ ] Error handling for LLM API calls (rate limits, malformed responses)
Remember: This isn't about following a step-by-step tutorial. It's about understanding the problem, making data-driven decisions, and proving your solution works through rigorous evaluation. The goal isn't a clean pipeline. It's a provably better pipeline. Good luck!
