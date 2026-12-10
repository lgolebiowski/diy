"""Step 4: the LLM judge. Scores one item on the six dimensions."""

import json
import time
from collections.abc import Callable

import instructor
from instructor.core.exceptions import InstructorError

import config
import labeling
import storage
from generate import _ask_llm, _reason
from models import JudgeLabel, JudgeScores, TraceRecord
from prompts import JUDGE_PROMPTS, build_judge_messages


class JudgeError(Exception):
    """The LLM could not be reached or gave no reply, so judging cannot go on."""


def check_temperatures() -> None:
    if not config.JUDGE_TEMPERATURE < config.GENERATOR_TEMPERATURE:
        raise ValueError(
            f"The judge temperature ({config.JUDGE_TEMPERATURE}) must be lower than "
            f"the generator's ({config.GENERATOR_TEMPERATURE})."
        )


def judge_item(
    client: instructor.Instructor, version: str, record: TraceRecord
) -> tuple[JudgeLabel | None, str | None, int]:
    """Return (label, error text, number of tries).

    A reply that never becomes valid scores comes back as label=None with the reason.
    An API failure raises JudgeError.
    """
    check_temperatures()
    messages = build_judge_messages(version, record)
    try:
        scores, _, problem, tries = _ask_llm(
            client,
            messages,
            model=config.JUDGE_MODEL,
            temperature=config.JUDGE_TEMPERATURE,
            response_model=JudgeScores,
        )
    except InstructorError as error:
        raise JudgeError(f"Judging {record.trace_id} failed: {_reason(error)}") from error
    if scores is None:
        return None, problem, tries
    label = JudgeLabel.from_scores(
        scores,
        trace_id=record.trace_id,
        model=config.JUDGE_MODEL,
        judge_prompt_version=version,
    )
    return label, None, tries


def save_judge_label(run: str, label: JudgeLabel) -> None:
    """Add one judge label to its record. The file is read again first, so labels saved meanwhile are kept."""
    records = labeling.load_gated_run(run)
    record = next((r for r in records if r.trace_id == label.trace_id), None)
    if record is None:
        raise ValueError(f"Run '{run}' has no record '{label.trace_id}'")
    if record.gate is None or not record.gate.passed or record.item is None:
        raise ValueError(f"Record '{label.trace_id}' did not pass the gate, so it is not judged")
    if record.judge_label(label.judge_prompt_version) is not None:
        raise ValueError(f"Record '{label.trace_id}' already has a {label.judge_prompt_version} label")
    record.add_judge_label(label)
    storage.save_traces(storage.traces_path(run), records)


def judge_run(
    client: instructor.Instructor,
    run: str,
    version: str,
    limit: int | None = None,
    write: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, list[tuple[str, str]]]:
    """Judge the gated items that have no label for this version yet.

    Returns (labels saved in this run, items that never got a valid reply with the reason).
    Scores are not printed: the human labeler must not see them before labeling.
    """
    if version not in JUDGE_PROMPTS:
        raise ValueError(f"Unknown judge prompt version '{version}'. Available: {', '.join(JUDGE_PROMPTS)}")
    if limit is not None and limit < 1:
        raise ValueError(f"The limit must be at least 1, got {limit}")
    check_temperatures()
    queue = labeling.label_queue(labeling.load_gated_run(run))
    todo = [record for record in queue if record.judge_label(version) is None]
    already = len(queue) - len(todo)
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        write(f"Nothing to judge: all {len(queue)} items have a {version} label.")
        return 0, []
    write(f"{version}: {len(queue)} items passed the gate, {already} already judged, judging {len(todo)} now.")

    judged = 0
    unjudged: list[tuple[str, str]] = []
    for number, record in enumerate(todo, start=1):
        if number > 1:
            sleep(config.JUDGE_DELAY_SECONDS)
        try:
            label, problem, tries = judge_item(client, version, record)
        except JudgeError as error:
            raise JudgeError(
                f"Stopped at {record.trace_id}; {already + judged} of {len(queue)} items have a {version} label.\n{error}"
            ) from error
        if label is None:
            unjudged.append((record.trace_id, problem or "no reason saved"))
            write(f"[{number}/{len(todo)}] {record.trace_id}: NO VALID REPLY after {tries} tries")
            continue
        save_judge_label(run, label)
        judged += 1
        write(f"[{number}/{len(todo)}] {record.trace_id}: judged" + (f" ({tries} tries)" if tries > 1 else ""))

    write(f"\n{judged} labeled in this run; {already + judged} of {len(queue)} items now have a {version} label.")
    if unjudged:
        write(f"{len(unjudged)} item(s) got no valid reply. Run the command again to retry them:")
        for trace_id, reason in unjudged:
            write(f"  {trace_id}: {reason.splitlines()[0] if reason.strip() else 'no reason saved'}")
    return judged, unjudged


def export_judge_labels(run: str, version: str) -> tuple[list[JudgeLabel], int]:
    """Write one version's judge labels to a JSON file. Returns them and the number of gated items."""
    path = storage.judge_labels_path(run, version)
    records = storage.load_traces(storage.traces_path(run))
    labels = [label for record in records if (label := record.judge_label(version)) is not None]
    if not labels:
        raise ValueError(
            f"Run '{run}' has no {version} labels to export. "
            f"Run: python pipeline.py judge --run {run} --version {version}"
        )
    text = json.dumps([label.model_dump(mode="json") for label in labels], indent=2)
    storage.write_text_atomic(path, text + "\n")
    gated = sum(bool(record.gate and record.gate.passed) for record in records)
    return labels, gated
