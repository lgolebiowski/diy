"""Step 1: generate Q&A items and save each one as a trace record."""

from datetime import datetime, timezone
from typing import Any

import instructor
import openai
from instructor.core.exceptions import InstructorError
from pydantic import BaseModel

import config
import storage
from models import QAItem, TraceRecord
from prompts import CATEGORY_TOPICS, build_messages


class GenerationError(Exception):
    """The LLM could not be reached or gave no reply, so the run cannot go on."""


def _reason(error: InstructorError) -> str:
    # An API error on a later try must not be hidden behind the earlier bad reply
    if isinstance(error.__cause__, openai.APIError):
        return str(error.__cause__)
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
    client: instructor.Instructor,
    messages: list[dict[str, str]],
    *,
    model: str | None = None,
    temperature: float | None = None,
    response_model: type[BaseModel] = QAItem,
) -> tuple[Any, Any, str | None, int]:
    """Return (reply, last completion, error text, number of tries).

    The model and temperature default to the generator's. A reply that never becomes a
    valid response_model comes back as None with the reason. Anything else that goes
    wrong is raised.
    """
    # Not "or": a temperature of 0.0 is a real value
    if model is None:
        model = config.GENERATOR_MODEL
    if temperature is None:
        temperature = config.GENERATOR_TEMPERATURE
    tries = 0

    def count_try(*args: Any, **kwargs: Any) -> None:
        nonlocal tries
        tries += 1

    client.on("completion:kwargs", count_try)  # runs before every try
    try:
        reply, completion = client.chat.completions.create_with_completion(
            model=model,
            temperature=temperature,
            response_model=response_model,
            messages=messages,
            max_retries=config.PARSE_RETRIES,
        )
        return reply, completion, None, tries
    except InstructorError as error:
        if not _is_invalid_output(error):
            raise
        return None, error.last_completion, _reason(error), tries  # type: ignore[attr-defined]
    finally:
        client.off("completion:kwargs", count_try)


def _check_same_setup(run: str, records: list[TraceRecord], variant: str) -> None:
    # One run, one setup: mixing prompts or models would make its results incomparable
    wanted_by_field = {
        "prompt_variant": variant,
        "generator_model": config.GENERATOR_MODEL,
    }
    for field, wanted in wanted_by_field.items():
        used = {getattr(record, field) for record in records}
        if used - {wanted}:
            raise ValueError(
                f"Run '{run}' was made with {field} {sorted(used)}, but this call "
                f"uses '{wanted}'. Start a new run instead."
            )


def generate_run(
    client: instructor.Instructor,
    run: str,
    variant: str,
    per_category: int,
    resume: bool = False,
) -> None:
    if per_category < 1:
        raise ValueError(f"Items per category must be at least 1, got {per_category}")
    path = storage.traces_path(run)
    # Checked before any call, so we never pay for items that cannot be saved
    if resume:
        if not path.exists():
            raise FileNotFoundError(f"Run '{run}' does not exist: nothing to resume.")
        records = storage.load_traces(path)
        _check_same_setup(run, records, variant)
    elif path.exists():
        raise FileExistsError(
            f"Run '{run}' already exists at {path}. "
            "Use another name, or add --resume to continue it."
        )
    else:
        records = []

    # Categories take turns, so a run that stops early is still roughly balanced
    jobs = [
        (f"{run}-{category}-{i + 1:02d}", category, i)
        for i in range(per_category)
        for category in config.CATEGORIES
    ]
    # Invalid records count as done: they are results, so they are not asked again
    done = {record.trace_id for record in records}
    todo = [job for job in jobs if job[0] not in done]
    saved = len(jobs) - len(todo)
    if not todo:
        print(f"Nothing to do: all {len(jobs)} items are already saved.")
        return
    if resume:
        print(f"Resuming: {saved} of {len(jobs)} items are already saved.")

    for trace_id, category, i in todo:
        topics = CATEGORY_TOPICS[category]
        messages = build_messages(variant, category, topics[i % len(topics)])
        try:
            item, completion, problem, tries = _ask_llm(client, messages)
        except InstructorError as error:
            raise GenerationError(
                f"Stopped at {trace_id}; {saved} of {len(jobs)} items are saved.\n"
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
        saved += 1
        if item is None:
            status = f"INVALID after {tries} tries: {problem.splitlines()[0]}"
        else:
            status = item.equipment_problem + (f" ({tries} tries)" if tries > 1 else "")
        print(f"[{saved}/{len(jobs)}] {trace_id}: {status}")
