"""Step 4: the LLM judge. Scores one item on the six dimensions."""

import instructor
from instructor.core.exceptions import InstructorError

import config
from generate import _ask_llm, _reason
from models import JudgeLabel, JudgeScores, TraceRecord
from prompts import build_judge_messages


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
