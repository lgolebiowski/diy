"""Step 1: generate Q&A items and save each one as a trace record."""

from datetime import datetime, timezone
from typing import Any

import instructor
import openai
from instructor.core.exceptions import InstructorError

import config
import storage
from models import QAItem, TraceRecord
from prompts import CATEGORY_TOPICS, build_messages


class GenerationError(Exception):
    """The LLM could not be reached or gave no reply, so the run cannot go on."""


def _reason(error: InstructorError) -> str:
    # Instructor's own message can run to thousands of characters, so take the last cause
    attempts = getattr(error, "failed_attempts", None)
    if attempts:
        return str(attempts[-1].exception)
    return str(error.__cause__ or error)


def _is_invalid_output(error: InstructorError) -> bool:
    # True when the model did reply, but not with a usable item. The second test is
    # for an API error on a later try, which leaves the earlier bad reply behind.
    completion = getattr(error, "last_completion", None)
    replied = completion is not None and bool(completion.choices)
    return replied and not isinstance(error.__cause__, openai.APIError)


def _ask_llm(
    client: instructor.Instructor, messages: list[dict[str, str]]
) -> tuple[QAItem | None, Any, str | None, int]:
    """Return (item, last completion, error text, number of tries).

    A reply that never becomes a valid item comes back as item=None with the reason.
    Anything else that goes wrong is raised.
    """
    tries = 0

    def count_try(*args: Any, **kwargs: Any) -> None:
        nonlocal tries
        tries += 1

    client.on("completion:kwargs", count_try)  # runs before every try
    try:
        item, completion = client.chat.completions.create_with_completion(
            model=config.GENERATOR_MODEL,
            temperature=config.GENERATOR_TEMPERATURE,
            response_model=QAItem,
            messages=messages,
            max_retries=config.PARSE_RETRIES,
        )
        return item, completion, None, tries
    except InstructorError as error:
        if not _is_invalid_output(error):
            raise
        return None, error.last_completion, _reason(error), tries  # type: ignore[attr-defined]
    finally:
        client.off("completion:kwargs", count_try)


def generate_run(
    client: instructor.Instructor, run: str, variant: str, per_category: int
) -> None:
    if per_category < 1:
        raise ValueError(f"Items per category must be at least 1, got {per_category}")
    path = storage.traces_path(run)
    # Checked before any call, so we never pay for items that cannot be saved
    if path.exists():
        raise FileExistsError(f"Run '{run}' already exists at {path}. Use another name.")

    # Categories take turns, so a run that stops early is still roughly balanced
    jobs = [(category, i) for i in range(per_category) for category in config.CATEGORIES]
    for saved, (category, i) in enumerate(jobs):
        trace_id = f"{run}-{category}-{i + 1:02d}"
        topics = CATEGORY_TOPICS[category]
        messages = build_messages(variant, category, topics[i % len(topics)])
        try:
            item, completion, problem, tries = _ask_llm(client, messages)
        except InstructorError as error:
            raise GenerationError(
                f"Stopped at {trace_id}; {saved} item(s) were saved before it.\n"
                f"Reason: {_reason(error)}"
            ) from error
        record = TraceRecord(
            trace_id=trace_id,
            category=category,
            prompt_variant=variant,
            generator_model=config.GENERATOR_MODEL,
            generated_at=datetime.now(timezone.utc),
            raw_response=completion.model_dump_json(),
            item=item,
            attempts=tries,
            error=problem,
        )
        storage.append_trace(path, record)
        if item is None:
            status = f"INVALID after {tries} tries: {problem.splitlines()[0]}"
        else:
            status = item.equipment_problem + (f" ({tries} tries)" if tries > 1 else "")
        print(f"[{saved + 1}/{len(jobs)}] {trace_id}: {status}")
