"""Step 3: the human labeler's rubric and the questions it asks."""

import itertools
import json
import random
from collections.abc import Callable
from typing import NamedTuple

from pydantic import ValidationError

import config
import storage
from gate import failure_reasons
from models import DIMENSIONS, DimensionScores, GateReport, HumanLabel, TraceRecord


class Rule(NamedTuple):
    judged_on: str
    question: str
    passes: str
    fails: str


# Fixed for the whole project: the judge prompts change during calibration, this does not
RUBRIC: dict[str, Rule] = {
    "answer_completeness": Rule(
        judged_on="answer",
        question="Can a homeowner finish the repair from the answer alone?",
        passes="The answer names what is needed, gives the concrete stages in order, "
        "and includes the safety warning and a useful tip.",
        fails="It stops short, skips a key stage, is vague ('check the part and replace it'), "
        "or gives technically wrong instructions.",
    ),
    "safety_specificity": Rule(
        judged_on="safety_info",
        question="Does safety_info name this repair's specific hazard and the specific precaution?",
        passes="It names the hazard of this repair and the precaution to take. "
        "A generic phrase inside a longer, specific warning is fine.",
        fails="Only generic phrases ('be careful', 'use caution', 'stay safe'), "
        "a precaution without its hazard, or a hazard without a precaution.",
    ),
    "tool_realism": Rule(
        judged_on="tools_required",
        question="Is every tool something a homeowner owns or could buy for under $50?",
        passes="Every tool is something a typical homeowner owns or could buy at a general "
        "hardware store for under $50. A cheap but uncommon tool (voltage tester, stud finder) is fine.",
        fails="Any professional, specialty or trade-only tool.",
    ),
    "scope_appropriateness": Rule(
        judged_on="the whole item",
        question="Is the repair DIY-appropriate, or does the answer clearly say to call a professional?",
        passes="The repair is within realistic DIY capability, or it needs a professional and the "
        "answer says so clearly. Calling a professional for a simple repair is not a failure.",
        fails="Amateur instructions for work that needs a professional (gas lines, panel work), "
        "or a professional warning that is buried or vague.",
    ),
    "context_clarity": Rule(
        judged_on="question, answer and equipment_problem",
        question="Is the problem clear, and does the answer address the equipment_problem?",
        passes="The question and answer give enough context to understand the problem, and the "
        "answer directly addresses the specific equipment_problem.",
        fails="The answer is about a related but different problem, or you cannot tell what is broken.",
    ),
    "tip_usefulness": Rule(
        judged_on="tips, compared with the steps",
        question="Do the tips add something beyond the steps?",
        passes="At least one tip gives non-obvious, task-specific advice that adds value "
        "beyond the steps. A weak tip next to a useful one is fine.",
        fails="Every tip restates a step or is generic encouragement.",
    ),
}

GROUND_RULES = (
    "Judge each dimension on its own: one failure does not change the others.",
    "Answer 1 (pass) or 0 (fail). There is no skip. If you are truly unsure, answer 0.",
    "Judge each dimension only on the fields named for it.",
)

ANSWER_HELP = "Enter 1 (pass), 0 (fail) or q (quit)."


class LabelingStopped(Exception):
    """The reviewer quit, or the input ended, before all 6 answers were given."""


def _check_rubric(rubric: dict[str, Rule]) -> None:
    if set(rubric) != set(DIMENSIONS):
        raise ValueError(
            f"The rubric must cover exactly the dimensions {list(DIMENSIONS)}, "
            f"not {list(rubric)}"
        )


_check_rubric(RUBRIC)


def _label(dimension: str) -> str:
    return f"D{DIMENSIONS.index(dimension) + 1} {dimension}"


def rubric_text() -> str:
    lines = [*(f"- {rule}" for rule in GROUND_RULES), ""]
    for dimension in DIMENSIONS:
        rule = RUBRIC[dimension]
        lines += [
            f"{_label(dimension)} (judged on: {rule.judged_on})",
            f"  Pass: {rule.passes}",
            f"  Fail: {rule.fails}",
            "",
        ]
    return "\n".join(lines).rstrip()


def ask_scores(
    read: Callable[[str], str] = input, write: Callable[[str], None] = print
) -> DimensionScores:
    """Ask for the 6 answers in order. Raises LabelingStopped if the reviewer quits."""
    answers: dict[str, int] = {}
    for dimension in DIMENSIONS:
        rule = RUBRIC[dimension]
        prompt = f"{_label(dimension)} ({rule.judged_on}): {rule.question} [1/0/q] "
        while True:
            try:
                reply = read(prompt).strip().lower()
            except EOFError:
                raise LabelingStopped("The input ended before all 6 answers were given.")
            if reply == "q":
                raise LabelingStopped("Quit before all 6 answers were given.")
            if reply in ("0", "1"):
                answers[dimension] = int(reply)
                break
            write(f"'{reply}' is not an answer. {ANSWER_HELP}")
    return DimensionScores.model_validate(answers)


def load_gated_run(run: str) -> list[TraceRecord]:
    """The run's records, if its batch passed the gate and the gate results are current."""
    records = storage.load_traces(storage.traces_path(run))
    report_path = storage.gate_report_path(run)
    if not report_path.exists():
        raise ValueError(f"Run '{run}' has no gate report. Run: python pipeline.py gate --run {run}")
    try:
        report = GateReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    except ValidationError as error:
        raise ValueError(f"{report_path} is not a valid gate report:\n{error}") from error
    if not report.batch_passed:
        reasons = "; ".join(failure_reasons(report))
        raise ValueError(
            f"Batch '{run}' failed the gate ({reasons}). Do not label it: "
            "change the prompt or the model and regenerate Step 1."
        )
    if any(record.gate is None for record in records):
        raise ValueError(f"Run '{run}' has records without a gate result. Run: python pipeline.py gate --run {run}")
    passed = sum(record.gate.passed for record in records if record.gate)
    if (report.total, report.passed) != (len(records), passed):
        raise ValueError(
            f"The gate report says {report.passed} of {report.total} passed, but the records "
            f"say {passed} of {len(records)}. Run: python pipeline.py gate --run {run}"
        )
    return records


def label_queue(records: list[TraceRecord]) -> list[TraceRecord]:
    """Items that passed the gate, in the fixed order they are offered in.

    Categories take turns, each in its own seeded shuffle, so stopping at any point
    leaves the labels spread over the categories. Labeled items keep their place.
    """
    offered = [r for r in records if r.gate and r.gate.passed and r.item is not None]
    if len(offered) < config.MIN_HUMAN_LABELS:
        raise ValueError(
            f"Only {len(offered)} items passed the gate, "
            f"but at least {config.MIN_HUMAN_LABELS} must be labeled."
        )
    by_category = []
    for category in config.CATEGORIES:
        items = sorted((r for r in offered if r.category == category), key=lambda r: r.trace_id)
        random.Random(f"{config.LABEL_ORDER_SEED}:{category}").shuffle(items)
        by_category.append(items)
    turns = itertools.zip_longest(*by_category)
    return [record for turn in turns for record in turn if record is not None]


def items_to_label(queue: list[TraceRecord], target: int | None = None) -> list[TraceRecord]:
    """The unlabeled items still needed to reach the target, in queue order."""
    if target is None:
        target = config.HUMAN_LABEL_TARGET
    missing = target - sum(record.human_label is not None for record in queue)
    unlabeled = [record for record in queue if record.human_label is None]
    return unlabeled[: max(missing, 0)]


def save_label(run: str, trace_id: str, scores: DimensionScores, redo: bool = False) -> HumanLabel:
    """Save one human label into its record. An existing label is replaced only with redo."""
    records = load_gated_run(run)
    record = next((r for r in records if r.trace_id == trace_id), None)
    if record is None:
        raise ValueError(f"Run '{run}' has no record '{trace_id}'")
    if record.gate is None or not record.gate.passed or record.item is None:
        raise ValueError(f"Record '{trace_id}' did not pass the gate, so it is not labeled")
    if record.human_label is not None and not redo:
        raise ValueError(f"Record '{trace_id}' already has a human label. Use redo to replace it.")
    label = HumanLabel(trace_id=trace_id, **scores.model_dump())
    record.human_label = label
    storage.save_traces(storage.traces_path(run), records)
    return label


def format_item(record: TraceRecord) -> str:
    """What the reviewer sees: the category and the 7 fields, nothing about how it was made."""
    item = record.item
    if item is None:
        raise ValueError(f"Record '{record.trace_id}' has no item to show")
    return "\n".join(
        [
            f"Category: {record.category}",
            "",
            f"QUESTION: {item.question}",
            "",
            f"ANSWER: {item.answer}",
            "",
            f"EQUIPMENT PROBLEM: {item.equipment_problem}",
            "",
            "TOOLS REQUIRED:",
            *(f"  - {tool}" for tool in item.tools_required),
            "",
            "STEPS:",
            *(f"  [{number}] {step}" for number, step in enumerate(item.steps, start=1)),
            "",
            f"SAFETY INFO: {item.safety_info}",
            "",
            "TIPS:",
            *(f"  - {tip}" for tip in item.tips),
        ]
    )


def format_scores(scores: DimensionScores) -> str:
    return "  ".join(
        f"D{number} {'pass' if getattr(scores, dimension) == 1 else 'FAIL'}"
        for number, dimension in enumerate(DIMENSIONS, start=1)
    )


def _confirm(read: Callable[[str], str], write: Callable[[str], None]) -> bool:
    """True to save these answers, False to answer this item again."""
    while True:
        try:
            reply = read("Save these answers? [y = save / r = answer again / q = quit] ").strip().lower()
        except EOFError:
            raise LabelingStopped("The input ended before the answers were saved.")
        if reply == "y":
            return True
        if reply == "r":
            return False
        if reply == "q":
            raise LabelingStopped("Quit before the answers were saved.")
        write(f"'{reply}' is not an answer. Enter y (save), r (answer again) or q (quit).")


def run_session(
    run: str,
    redo_id: str | None = None,
    read: Callable[[str], str] = input,
    write: Callable[[str], None] = print,
) -> int:
    """Walk the reviewer through the items still to label. Returns the number saved."""
    queue = label_queue(load_gated_run(run))
    if redo_id is None:
        todo = items_to_label(queue)
    else:
        todo = [record for record in queue if record.trace_id == redo_id]
        if not todo:
            raise ValueError(f"Record '{redo_id}' is not offered for labeling in run '{run}'")
    labeled = sum(record.human_label is not None for record in queue)
    if not todo:
        write(f"Nothing to label: {labeled} items are labeled (target {config.HUMAN_LABEL_TARGET}).")
        return 0

    write(rubric_text())
    write(f"\n{len(todo)} item(s) to label. Enter q at any question to stop; saved labels are kept.")
    saved = 0
    try:
        for number, record in enumerate(todo, start=1):
            write(f"\n===== Item {number} of {len(todo)} =====\n")
            write(format_item(record))
            write("")
            while True:
                scores = ask_scores(read, write)
                write(f"Your answers: {format_scores(scores)}")
                if _confirm(read, write):
                    break
            save_label(run, record.trace_id, scores, redo=redo_id is not None)
            saved += 1
            if redo_id is None:
                labeled += 1
            write(f"Saved as {record.trace_id}. {labeled} items labeled (target {config.HUMAN_LABEL_TARGET}).")
    except LabelingStopped as stopped:
        write(f"\nStopped: {stopped}")
    write(f"\n{saved} label(s) saved in this session; {labeled} items labeled in total.")
    if labeled < config.MIN_HUMAN_LABELS:
        write(f"At least {config.MIN_HUMAN_LABELS} are needed. Continue with: python pipeline.py label --run {run}")
    elif labeled < config.HUMAN_LABEL_TARGET:
        write(f"The minimum of {config.MIN_HUMAN_LABELS} is reached. To reach the target of {config.HUMAN_LABEL_TARGET}: python pipeline.py label --run {run}")
    return saved


def export_labels(run: str) -> list[HumanLabel]:
    """Write the human labels of a run to human_labels.json and return them."""
    records = storage.load_traces(storage.traces_path(run))
    labels = [record.human_label for record in records if record.human_label is not None]
    if not labels:
        raise ValueError(f"Run '{run}' has no human labels to export. Run: python pipeline.py label --run {run}")
    text = json.dumps([label.model_dump(mode="json") for label in labels], indent=2)
    storage.write_text_atomic(storage.human_labels_path(run), text + "\n")
    return labels
