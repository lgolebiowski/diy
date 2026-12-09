"""Step 2: the quality gate. Free checks that decide which items go on to labeling."""

import itertools
import re
import sys
from collections import Counter
from typing import get_args

import config
import storage
from models import GateCheck, GateReport, GateResult, TraceRecord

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


def build_report(run: str, records: list[TraceRecord], results: list[GateResult]) -> GateReport:
    """The batch outcome: counts before and after the gate, plus the thresholds it used."""
    if not records:
        raise ValueError(f"Run '{run}' has no records to gate")
    if len(records) != len(results):
        raise ValueError(f"{len(records)} records but {len(results)} gate results")
    failed = Counter(check for result in results for check in result.failed_checks)
    return GateReport(
        run=run,
        total=len(records),
        passed=sum(result.passed for result in results),
        dropped_by_check={check: failed.get(check, 0) for check in get_args(GateCheck)},
        counts_generated={c: sum(r.category == c for r in records) for c in config.CATEGORIES},
        counts_passed={
            c: sum(r.category == c and result.passed for r, result in zip(records, results))
            for c in config.CATEGORIES
        },
        min_pass_rate=config.MIN_GATE_PASS_RATE,
        min_category_share=config.MIN_CATEGORY_SHARE,
    )


def failure_reasons(report: GateReport) -> list[str]:
    """Why the batch may not go on to labeling; empty if it may."""
    reasons = []
    if report.pass_rate < report.min_pass_rate:
        reasons.append(f"pass rate {report.pass_rate:.1%} is below {report.min_pass_rate:.0%}")
    for category, share in report.category_shares.items():
        if share < report.min_category_share:
            reasons.append(f"{category} is {share:.1%} of the passed items, below {report.min_category_share:.0%}")
    return reasons


def summarize(records: list[TraceRecord], results: list[GateResult], report: GateReport) -> str:
    lines = [f"{report.run}: {report.passed} of {report.total} pass ({report.pass_rate:.1%}, need {report.min_pass_rate:.0%})"]
    lines += [f"  {check}: {count}" for check, count in report.dropped_by_check.items() if count]
    for category in config.CATEGORIES:
        generated, passed = report.counts_generated[category], report.counts_passed[category]
        lines.append(f"  {category}: {passed}/{generated} passed, {report.category_shares[category]:.1%} of the batch")
    lines.append(f"  need each category at {report.min_category_share:.0%} or more")
    lines.append("  BATCH PASSES" if report.batch_passed else "  BATCH FAILS")
    lines += [
        f"  dropped {record.trace_id}: {result.failed_checks}"
        for record, result in zip(records, results)
        if not result.passed
    ]
    candidates = duplicate_candidates(records, results)
    lines.append(f"  {len(candidates)} candidate pairs (overlap >= {config.DUPLICATE_CANDIDATE_OVERLAP}), not dropped")
    lines += [f"    {overlap:.2f} {first} ~ {second}" for first, second, overlap in candidates]
    return "\n".join(lines)


def gate_run(run: str) -> tuple[GateReport, str]:
    """Gate a saved run: write each result into its record, then the batch report."""
    path = storage.traces_path(run)
    records = storage.load_traces(path)
    results = check_batch(records)
    report = build_report(run, records, results)
    labeled_ids_with_new_result = [
        r.trace_id
        for r, result in zip(records, results)
        if r.human_label is not None and r.gate != result
    ]
    if labeled_ids_with_new_result:
        count = len(labeled_ids_with_new_result)
        shown = ", ".join(labeled_ids_with_new_result[:5]) + (f" and {count - 5} more" if count > 5 else "")
        raise ValueError(
            f"The gate would change the result of {count} labeled item(s): {shown}. Nothing was written. "
            "A labeled item must keep its gate result: undo the change that affected it, or start a new run."
        )
    for record, result in zip(records, results):
        record.gate = result
    storage.save_traces(path, records)
    storage.write_text_atomic(storage.gate_report_path(run), report.model_dump_json(indent=2) + "\n")
    return report, summarize(records, results, report)


if __name__ == "__main__":
    # Free preview that saves nothing: .venv/bin/python gate.py [run]
    run = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    records = storage.load_traces(storage.traces_path(run))
    results = check_batch(records)
    print(summarize(records, results, build_report(run, records, results)))
