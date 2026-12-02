"""Pydantic models for the DIY-repair synthetic data pipeline."""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, computed_field, field_validator

Category = Literal[
    "appliance_repair",
    "plumbing_repair",
    "electrical_repair",
    "hvac_maintenance",
    "general_home_repair",
]

# Binary score: 1 = pass, 0 = fail
Score = Literal[0, 1]

DIMENSIONS: tuple[str, ...] = (
    "answer_completeness",  # D1
    "safety_specificity",  # D2
    "tool_realism",  # D3
    "scope_appropriateness",  # D4
    "context_clarity",  # D5
    "tip_usefulness",  # D6
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class QAItem(BaseModel):
    """The 7-field generated Q&A item (Step 1 output, validated in Step 2)."""

    question: str = Field(
        min_length=1,
        description="A realistic DIY repair question from a homeowner",
    )
    answer: str = Field(
        min_length=1,
        description="A clear, actionable answer with step-by-step guidance",
    )
    equipment_problem: str = Field(
        min_length=1,
        description="The specific problem being addressed (e.g. 'dripping faucet')",
    )
    tools_required: list[str] = Field(
        min_length=1,
        description="Tools a typical homeowner would realistically own",
    )
    steps: list[str] = Field(
        min_length=3,
        description="Ordered, numbered repair steps (at least 3)",
    )
    safety_info: str = Field(
        min_length=1,
        description="Relevant safety warnings and precautions",
    )
    tips: list[str] = Field(
        min_length=1,
        description="Practical tips to make the repair easier or more reliable",
    )


class RecordLabel(BaseModel):
    """Base 6-dimension binary label record."""

    trace_id: str
    answer_completeness: Score
    safety_specificity: Score
    tool_realism: Score
    scope_appropriateness: Score
    context_clarity: Score
    tip_usefulness: Score
    timestamp: datetime = Field(default_factory=_now)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def overall_pass(self) -> bool:
        """True only if all 6 dimensions pass."""
        return all(getattr(self, d) == 1 for d in DIMENSIONS)


class HumanLabel(RecordLabel):
    labeler: Literal["human"] = "human"


class JudgeLabel(RecordLabel):
    labeler: Literal["llm_judge"] = "llm_judge"
    judge_prompt_version: str
    model: str


class GateResult(BaseModel):
    """Step 2 outcome for one item."""

    passed: bool
    # Names of failed checks, e.g. "schema", "safety_info_too_short", "duplicate"
    failed_checks: list[str] = Field(default_factory=list)


class TraceRecord(BaseModel):
    """Per-item audit record assembled across Steps 1-4."""

    trace_id: str

    # Step 1 - generation
    category: Category
    prompt_variant: str  # e.g. "baseline", "corrected_v1"
    generator_model: str
    generated_at: datetime
    raw_response: str
    item: QAItem | None = None  # None if the response failed schema validation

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
