"""Pydantic models for the DIY-repair synthetic data pipeline."""

from datetime import datetime, timezone
from typing import Annotated, Literal, get_args

from pydantic import (
    BaseModel,
    Field,
    StringConstraints,
    computed_field,
    field_validator,
    model_validator,
)

Category = Literal[
    "appliance_repair",
    "plumbing_repair",
    "electrical_repair",
    "hvac_maintenance",
    "general_home_repair",
]

# Binary score: 1 = pass, 0 = fail
Score = Literal[0, 1]

# A string that still has content after surrounding whitespace is stripped
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# Per-item gate checks (Step 2). Batch-level distribution is reported separately.
GateCheck = Literal[
    "schema",
    "answer_too_short",  # D1
    "safety_info_too_short",  # D2
    "safety_generic_phrase",  # D2
    "tool_blocklisted",  # D3
    "scope_unflagged_hazard",  # D4
    "context_mismatch",  # D5
    "tip_too_short",  # D6
    "tip_generic_phrase",  # D6
    "duplicate",
]


class DimensionScores(BaseModel):
    """The 6 binary quality dimensions, shared by the human and the judge."""

    answer_completeness: Score  # D1
    safety_specificity: Score  # D2
    tool_realism: Score  # D3
    scope_appropriateness: Score  # D4
    context_clarity: Score  # D5
    tip_usefulness: Score  # D6


DIMENSIONS: tuple[str, ...] = tuple(DimensionScores.model_fields)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class QAItem(BaseModel):
    """The 7-field generated Q&A item (Step 1 output, validated in Step 2)."""

    question: NonEmptyStr = Field(
        description="A realistic DIY repair question from a homeowner",
    )
    answer: NonEmptyStr = Field(
        description="A clear, actionable answer with step-by-step guidance",
    )
    equipment_problem: NonEmptyStr = Field(
        description="The specific problem being addressed (e.g. 'dripping faucet')",
    )
    tools_required: list[NonEmptyStr] = Field(
        min_length=1,
        description="Tools a typical homeowner would realistically own",
    )
    steps: list[NonEmptyStr] = Field(
        min_length=3,
        description="Ordered, numbered repair steps (at least 3)",
    )
    safety_info: NonEmptyStr = Field(
        description="Relevant safety warnings and precautions",
    )
    tips: list[NonEmptyStr] = Field(
        min_length=1,
        description="Practical tips to make the repair easier or more reliable",
    )


class RecordLabel(DimensionScores):
    """Base label record: the 6 scores plus who/when metadata."""

    trace_id: str
    timestamp: datetime = Field(default_factory=_now)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall_pass(self) -> bool:
        """True only if all 6 dimensions pass."""
        return all(getattr(self, d) == 1 for d in DIMENSIONS)


class HumanLabel(RecordLabel):
    labeler: Literal["human"] = "human"


class _JudgeReasoning(BaseModel):
    reasoning: str = Field(
        default="",
        description="Brief justification, citing each dimension that fails",
    )


# _JudgeReasoning is listed last so that `reasoning` comes first in the schema
# and the model explains itself before it scores.
class JudgeScores(DimensionScores, _JudgeReasoning):
    """What the judge LLM returns (the Instructor response_model for Step 4)."""


class JudgeLabel(RecordLabel):
    labeler: Literal["llm_judge"] = "llm_judge"
    judge_prompt_version: str
    model: str
    reasoning: str = ""

    @classmethod
    def from_scores(
        cls, scores: JudgeScores, *, trace_id: str, model: str, judge_prompt_version: str
    ) -> "JudgeLabel":
        """Wrap the LLM's scores with the metadata that code is responsible for."""
        return cls(
            **scores.model_dump(),
            trace_id=trace_id,
            model=model,
            judge_prompt_version=judge_prompt_version,
        )


class GateResult(BaseModel):
    """Step 2 outcome for one item."""

    passed: bool
    failed_checks: list[GateCheck] = Field(default_factory=list)


class GateReport(BaseModel):
    """Step 2 outcome for a whole run, with the settings it was checked against."""

    run: str
    total: int = Field(ge=1)
    passed: int = Field(ge=0)
    dropped_by_check: dict[GateCheck, int]  # one item can fail several checks
    counts_generated: dict[Category, int]
    counts_passed: dict[Category, int]
    min_pass_rate: float
    min_category_share: float

    @model_validator(mode="after")
    def _counts_add_up(self) -> "GateReport":
        categories = set(get_args(Category))
        for name, counts, expected in (
            ("counts_generated", self.counts_generated, self.total),
            ("counts_passed", self.counts_passed, self.passed),
        ):
            if set(counts) != categories:
                raise ValueError(f"{name} must have exactly the 5 categories")
            if sum(counts.values()) != expected:
                raise ValueError(f"{name} adds up to {sum(counts.values())}, not {expected}")
        if any(self.counts_passed[c] > self.counts_generated[c] for c in categories):
            raise ValueError("a category cannot pass more items than it generated")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float:
        return self.passed / self.total

    @computed_field  # type: ignore[prop-decorator]
    @property
    def category_shares(self) -> dict[Category, float]:
        """Share of the passed items per category (all 0 if nothing passed)."""
        return {
            c: n / self.passed if self.passed else 0.0
            for c, n in self.counts_passed.items()
        }

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duplicates_removed(self) -> int:
        return self.dropped_by_check.get("duplicate", 0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def batch_passed(self) -> bool:
        """The batch may go on to labeling only if the pass rate and every share are high enough."""
        shares_ok = all(s >= self.min_category_share for s in self.category_shares.values())
        return self.pass_rate >= self.min_pass_rate and shares_ok


class TraceRecord(BaseModel):
    """Per-item audit record assembled across Steps 1-4."""

    trace_id: str

    # Step 1 - generation
    category: Category
    prompt_variant: str  # e.g. "baseline", "corrected_v1"
    generator_model: str
    generated_at: datetime
    raw_response: str  # the last reply, also when it never became a valid item
    item: QAItem | None = None  # None if the reply never became a valid item
    attempts: int | None = Field(default=None, ge=1)  # LLM tries; None = not recorded
    error: str | None = None  # why item is None

    @model_validator(mode="after")
    def _error_exactly_when_invalid(self) -> "TraceRecord":
        if (self.item is None) != (self.error is not None):
            raise ValueError("error must be set exactly when item is None")
        return self

    # Step 2 - gate
    gate: GateResult | None = None

    # Step 3 - human label (optional: only >= 20 items get one)
    human_label: HumanLabel | None = None

    # Step 4 - LLM judge labels, one per judge prompt version (oldest first)
    llm_labels: list[JudgeLabel] = Field(default_factory=list)

    @field_validator("llm_labels")
    @classmethod
    def _unique_versions(cls, labels: list[JudgeLabel]) -> list[JudgeLabel]:
        versions = [label.judge_prompt_version for label in labels]
        if len(versions) != len(set(versions)):
            raise ValueError("only one judge label per judge_prompt_version")
        return labels

    def add_judge_label(self, label: JudgeLabel) -> None:
        """Append a judge run; never overwrites an earlier prompt version."""
        self.llm_labels = self._unique_versions([*self.llm_labels, label])

    def judge_label(self, version: str) -> JudgeLabel | None:
        """The label from one judge prompt version, or None if it was not run."""
        return next(
            (x for x in self.llm_labels if x.judge_prompt_version == version), None
        )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def agreement(self) -> dict[str, dict[str, bool]] | None:
        """Judge prompt version -> per-dimension match with the human label.

        None until the human label and at least one judge label exist.
        """
        if self.human_label is None or not self.llm_labels:
            return None
        return {
            label.judge_prompt_version: {
                d: getattr(self.human_label, d) == getattr(label, d)
                for d in DIMENSIONS
            }
            for label in self.llm_labels
        }


# Step 5 - analysis. The six dimensions, plus the item passing all six
DIMENSIONS_WITH_OVERALL: tuple[str, ...] = (*DIMENSIONS, "overall_pass")


class PassStat(BaseModel):
    """How many items were counted for one dimension, and how many of them pass."""

    n: int = Field(ge=0)
    passes: int = Field(ge=0)

    @model_validator(mode="after")
    def _passes_within_n(self) -> "PassStat":
        if self.passes > self.n:
            raise ValueError(f"passes ({self.passes}) cannot be more than n ({self.n})")
        return self

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rate(self) -> float | None:
        """None when nothing was counted: an empty segment has no rate, not a rate of 0."""
        return self.passes / self.n if self.n else None


class AgreementStat(BaseModel):
    """Judge against human on the items that have both labels, for one dimension."""

    both_pass: int = Field(ge=0)  # human 1, judge 1
    both_fail: int = Field(ge=0)  # human 0, judge 0
    judge_too_strict: int = Field(ge=0)  # human 1, judge 0
    judge_too_lenient: int = Field(ge=0)  # human 0, judge 1

    @computed_field  # type: ignore[prop-decorator]
    @property
    def n(self) -> int:
        return self.both_pass + self.both_fail + self.judge_too_strict + self.judge_too_lenient

    @computed_field  # type: ignore[prop-decorator]
    @property
    def agreement(self) -> float | None:
        """Share of items where the two labels match. None when no item has both labels."""
        return (self.both_pass + self.both_fail) / self.n if self.n else None


class SegmentMetrics(BaseModel):
    """Step 5 numbers for one group of gated items. Every table has the 6 dimensions plus overall_pass."""

    segment_type: Literal["overall", "category", "prompt_variant"]
    name: str  # "all" for the overall segment, else the category or the variant
    gated_items: int = Field(ge=0)
    human: dict[str, PassStat]  # the human-labeled items
    judge: dict[str, PassStat]  # every judged item
    judge_on_human_labeled: dict[str, PassStat]  # the judge on the items that have both labels
    agreement: dict[str, AgreementStat]

    @model_validator(mode="after")
    def _tables_have_every_dimension(self) -> "SegmentMetrics":
        expected = set(DIMENSIONS_WITH_OVERALL)
        for table_name in ("human", "judge", "judge_on_human_labeled", "agreement"):
            table = getattr(self, table_name)
            if set(table) != expected:
                raise ValueError(
                    f"{table_name} must have exactly these keys: {', '.join(DIMENSIONS_WITH_OVERALL)}"
                )
        return self


class AnalysisReport(BaseModel):
    """Step 5 outcome for one run and one judge prompt version."""

    run: str
    judge_prompt_version: str
    gate: GateReport  # carries the category counts used by the distribution chart
    segments: list[SegmentMetrics]

    @model_validator(mode="after")
    def _one_overall_and_no_repeats(self) -> "AnalysisReport":
        keys = [(s.segment_type, s.name) for s in self.segments]
        if len(keys) != len(set(keys)):
            raise ValueError("two segments share the same type and name")
        if sum(s.segment_type == "overall" for s in self.segments) != 1:
            raise ValueError("a report needs exactly one overall segment")
        return self
