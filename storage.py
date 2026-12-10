"""Trace records on disk: one TraceRecord per line (JSON Lines), one file per run."""

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

import config
from models import QAItem, TraceRecord


def traces_path(run: str) -> Path:
    # The name becomes a folder, so it must not be able to point outside data/
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run):
        raise ValueError(
            f"Invalid run name '{run}'. Use only letters, digits, '_' and '-'."
        )
    return config.DATA_DIR / run / "traces.jsonl"


def load_traces(path: Path) -> list[TraceRecord]:
    if not path.exists():
        raise FileNotFoundError(f"No saved records at {path}")
    records = []
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                records.append(TraceRecord.model_validate_json(line))
            except ValidationError as error:
                # Never skip a bad line: a missing record would distort the pass rates
                raise ValueError(
                    f"{path}, line {number} is not a valid trace record:\n{error}"
                ) from error
    return records


def append_trace(path: Path, record: TraceRecord) -> None:
    # Loading first also stops us from appending to a damaged file
    saved = load_traces(path) if path.exists() else []
    if any(r.trace_id == record.trace_id for r in saved):
        raise ValueError(f"{path} already has a record with trace_id '{record.trace_id}'")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")


def gate_report_path(run: str) -> Path:
    return traces_path(run).with_name("gate_report.json")


def human_labels_path(run: str) -> Path:
    return traces_path(run).with_name("human_labels.json")


def judge_labels_path(run: str, version: str) -> Path:
    # The version becomes part of a file name, so it gets the same check as a run name
    if not re.fullmatch(r"[A-Za-z0-9_-]+", version):
        raise ValueError(
            f"Invalid judge version '{version}'. Use only letters, digits, '_' and '-'."
        )
    return traces_path(run).with_name(f"judge_labels_{version}.json")


def write_text_atomic(path: Path, text: str) -> None:
    """Replace the file in one step, so a crash leaves the old file or the new one, never half."""
    if not path.parent.is_dir():
        raise FileNotFoundError(f"Folder {path.parent} does not exist")
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as f:
        temp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def save_traces(path: Path, records: list[TraceRecord]) -> None:
    """Rewrite the whole file, for steps that add to records already saved."""
    ids = [r.trace_id for r in records]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Cannot save {path}: two records share a trace_id")
    write_text_atomic(path, "".join(r.model_dump_json() + "\n" for r in records))


if __name__ == "__main__":
    # Free check with placeholder data, in a temporary folder that is deleted afterwards
    sample = TraceRecord(
        trace_id="sample-001",
        category="plumbing_repair",
        prompt_variant="baseline",
        generator_model=config.GENERATOR_MODEL,
        generated_at=datetime.now(timezone.utc),
        raw_response="{}",
        item=QAItem(
            question="Sample question?",
            answer="Sample answer.",
            equipment_problem="sample problem",
            tools_required=["sample tool"],
            steps=["first", "second", "third"],
            safety_info="Sample safety information.",
            tips=["Sample tip."],
        ),
    )
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "traces.jsonl"
        append_trace(path, sample)
        print(path.read_text(encoding="utf-8"))
        if load_traces(path) != [sample]:
            raise SystemExit("The reloaded record differs from the saved one.")
    print("OK: the saved record reloads unchanged.")
