"""Step 2: the quality gate. Free checks that decide which items go on to labeling."""

import itertools
import re
import sys
from collections import Counter

import config
import storage
from models import GateCheck, GateResult, TraceRecord

# Phrases that say nothing specific about a hazard or a tip
GENERIC_PHRASES = ("be careful", "use caution", "stay safe", "good luck")
BLOCKED_TOOLS = ("professional grade", "trade only")
# Work a homeowner should not attempt. Naming it requires saying to call a professional
HAZARD = re.compile(
    r"\b(?:gas line|gas valve|gas supply|natural gas|refrigerant|freon|capacitor|asbestos"
    r"|lead paint|load bearing|carbon monoxide|live wire|main breaker|replace the breaker"
    r"|service panel|panel cover|inside the panel|240 ?volts?|240 ?v)\b"
)
PROFESSIONAL = re.compile(
    r"\b(?:professional|licensed|electrician|plumber|technician|contractor|qualified"
    r"|hire a|call (?:a|an|your))\b"
)
# Words too common to show that an answer is about the problem
FILLER = {"with", "that", "does", "from", "your", "keeps", "when", "what", "this", "have"}
QUESTION_STOP = {
    "the", "a", "an", "is", "are", "my", "i", "to", "do", "how", "what", "why", "can", "should",
    "does", "did", "of", "in", "on", "it", "and", "or", "for", "with", "that", "this", "me", "be",
    "get", "if", "when", "not", "you", "your", "we", "our", "so", "at", "by", "from", "as",
}


def _plain(text: str) -> str:
    return text.lower().replace("-", " ")


def _only_generic(text: str) -> bool:
    """True if the text has a generic phrase and little else."""
    plain = _plain(text)
    if not any(phrase in plain for phrase in GENERIC_PHRASES):
        return False
    for phrase in GENERIC_PHRASES:
        plain = plain.replace(phrase, " ")
    left = re.sub(r"[^a-z0-9]+", " ", plain).strip()
    return len(left) < config.GENERIC_REMAINDER_MIN_CHARS


def _stems(text: str) -> set[str]:
    # First 5 letters, so "leaking" and "leaks" count as the same word
    return {w[:5] for w in re.findall(r"[a-z]{4,}", _plain(text)) if w not in FILLER}


def check_item(record: TraceRecord) -> GateResult:
    item = record.item
    if item is None:
        return GateResult(passed=False, failed_checks=["schema"])

    failed: list[GateCheck] = []
    if len(item.answer) < config.ANSWER_MIN_CHARS:
        failed.append("answer_too_short")
    if len(item.safety_info) < config.SAFETY_MIN_CHARS:
        failed.append("safety_info_too_short")
    if _only_generic(item.safety_info):
        failed.append("safety_generic_phrase")
    if any(blocked in _plain(tool) for tool in item.tools_required for blocked in BLOCKED_TOOLS):
        failed.append("tool_blocklisted")
    text = _plain(" ".join([item.answer, *item.steps, item.safety_info]))
    if HAZARD.search(text) and not PROFESSIONAL.search(text):
        failed.append("scope_unflagged_hazard")
    problem = _stems(item.equipment_problem)
    if problem and not problem & _stems(item.answer):
        failed.append("context_mismatch")
    if any(len(tip) < config.TIP_MIN_CHARS for tip in item.tips):
        failed.append("tip_too_short")
    if all(_only_generic(tip) for tip in item.tips):
        failed.append("tip_generic_phrase")
    return GateResult(passed=not failed, failed_checks=failed)


def _normalized_question(question: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", question.lower().replace("’", "'")).split())


def _question_words(question: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]+", question.lower()) if w not in QUESTION_STOP}


def check_batch(records: list[TraceRecord]) -> list[GateResult]:
    """Per-item checks, plus `duplicate` for a repeat of an earlier question.

    The first copy stays, but only a copy that passed the other checks counts as
    the first one. Otherwise a dropped copy would take its later twin down with it.
    """
    results = [check_item(record) for record in records]
    kept: set[str] = set()
    for record, result in zip(records, results):
        if record.item is None:
            continue
        question = _normalized_question(record.item.question)
        if question in kept:
            result.failed_checks.append("duplicate")
            result.passed = False
        elif result.passed:
            kept.add(question)
    return results


def duplicate_candidates(
    records: list[TraceRecord], results: list[GateResult]
) -> list[tuple[str, str, float]]:
    """Pairs of passed items whose questions overlap enough to be worth a closer look.

    Reported only, nothing is dropped. Each pair is (earlier id, later id, overlap).
    """
    passed = [
        (r.trace_id, _question_words(r.item.question))
        for r, result in zip(records, results)
        if result.passed and r.item is not None
    ]
    pairs = []
    for (first_id, a), (second_id, b) in itertools.combinations(passed, 2):
        overlap = len(a & b) / len(a | b) if a | b else 0.0
        if overlap >= config.DUPLICATE_CANDIDATE_OVERLAP:
            pairs.append((first_id, second_id, overlap))
    return sorted(pairs, key=lambda pair: -pair[2])


if __name__ == "__main__":
    # Free preview on a saved run: .venv/bin/python gate.py [run]
    run = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    records = storage.load_traces(storage.traces_path(run))
    results = check_batch(records)
    print(f"{run}: {sum(result.passed for result in results)} of {len(results)} pass")
    for check, count in Counter(c for r in results for c in r.failed_checks).most_common():
        print(f"  {check}: {count}")
    for record, result in zip(records, results):
        if not result.passed:
            print(f"  dropped {record.trace_id}: {result.failed_checks}")
    candidates = duplicate_candidates(records, results)
    print(f"  {len(candidates)} candidate pairs (overlap >= {config.DUPLICATE_CANDIDATE_OVERLAP}), not dropped")
    for first, second, overlap in candidates:
        print(f"    {overlap:.2f} {first} ~ {second}")
