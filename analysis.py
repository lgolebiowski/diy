"""Step 5 numbers: pass rates and human/judge agreement per segment.

Only computes. Reading files, guards and charts live elsewhere.
"""

from collections.abc import Sequence
from typing import Literal

import config
from models import (
    DIMENSIONS_WITH_OVERALL,
    AgreementStat,
    HumanLabel,
    JudgeLabel,
    PassStat,
    RecordLabel,
    SegmentMetrics,
    TraceRecord,
)


def _passes(label: RecordLabel, key: str) -> bool:
    return getattr(label, key) == 1


def pass_table(labels: Sequence[RecordLabel]) -> dict[str, PassStat]:
    """For each of the six dimensions and overall_pass: how many labels pass."""
    return {
        key: PassStat(n=len(labels), passes=sum(_passes(label, key) for label in labels))
        for key in DIMENSIONS_WITH_OVERALL
    }


def agreement_table(
    pairs: Sequence[tuple[HumanLabel, JudgeLabel]],
) -> dict[str, AgreementStat]:
    """For each key: the 2x2 count of judge against human, over items that have both labels."""
    table = {}
    for key in DIMENSIONS_WITH_OVERALL:
        both_pass = both_fail = judge_too_strict = judge_too_lenient = 0
        for human, judge in pairs:
            human_passes = _passes(human, key)
            judge_passes = _passes(judge, key)
            if human_passes and judge_passes:
                both_pass += 1
            elif not human_passes and not judge_passes:
                both_fail += 1
            elif human_passes and not judge_passes:
                judge_too_strict += 1
            else:
                judge_too_lenient += 1
        table[key] = AgreementStat(
            both_pass=both_pass,
            both_fail=both_fail,
            judge_too_strict=judge_too_strict,
            judge_too_lenient=judge_too_lenient,
        )
    return table


def segment_metrics(
    segment_type: Literal["overall", "category", "prompt_variant"],
    name: str,
    records: Sequence[TraceRecord],
    version: str,
) -> SegmentMetrics:
    """The numbers for one group of gated records, using the judge labels of one version."""
    for record in records:
        if record.gate is None or not record.gate.passed:
            raise ValueError(f"Record '{record.trace_id}' did not pass the gate, so it cannot be analysed")
    human_labels: list[HumanLabel] = []
    judge_labels: list[JudgeLabel] = []
    pairs: list[tuple[HumanLabel, JudgeLabel]] = []
    for record in records:
        human = record.human_label
        judge = record.judge_label(version)
        if human is not None:
            human_labels.append(human)
        if judge is not None:
            judge_labels.append(judge)
        if human is not None and judge is not None:
            pairs.append((human, judge))
    return SegmentMetrics(
        segment_type=segment_type,
        name=name,
        gated_items=len(records),
        human=pass_table(human_labels),
        judge=pass_table(judge_labels),
        judge_on_human_labeled=pass_table([judge for _, judge in pairs]),
        agreement=agreement_table(pairs),
    )


def build_segments(records: Sequence[TraceRecord], version: str) -> list[SegmentMetrics]:
    """Overall, then each category, then each prompt variant (in the order they first appear)."""
    segments = [segment_metrics("overall", "all", records, version)]
    for category in config.CATEGORIES:
        in_category = [r for r in records if r.category == category]
        segments.append(segment_metrics("category", category, in_category, version))
    for variant in dict.fromkeys(r.prompt_variant for r in records):
        with_variant = [r for r in records if r.prompt_variant == variant]
        segments.append(segment_metrics("prompt_variant", variant, with_variant, version))
    return segments
