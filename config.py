"""Settings shared by the notebook and the pipeline steps."""

from pathlib import Path
from typing import get_args

from models import DIMENSIONS_WITH_OVERALL, Category

# LLM access through OpenRouter
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GENERATOR_MODEL = "mistralai/mistral-small-2603"
JUDGE_MODEL = "google/gemini-3.8-flash"
GENERATOR_TEMPERATURE = 0.9
JUDGE_TEMPERATURE = 0.0  # must be lower than the generator's
JUDGE_DELAY_SECONDS = 0.5  # pause between judge calls, so the API is not hammered
REQUEST_TIMEOUT_SECONDS = 90
# Instructor asks again when a reply is invalid: 2 retries = at most 3 tries per item
PARSE_RETRIES = 2

# Dataset size: 12 per category, so >= 50 items can survive the Step 2 gate
CATEGORIES: list[Category] = list(get_args(Category))
ITEMS_PER_CATEGORY = 12
N_ITEMS = ITEMS_PER_CATEGORY * len(CATEGORIES)

# Step 2 gate. Shared by every run, so baseline and corrected stay comparable
ANSWER_MIN_CHARS = 150
SAFETY_MIN_CHARS = 80  # the spec's example
TIP_MIN_CHARS = 40
GENERIC_REMAINDER_MIN_CHARS = 60  # text left after cutting out phrases like "be careful"
DUPLICATE_CANDIDATE_OVERLAP = 0.3  # word overlap of two questions that makes them a candidate pair
MIN_GATE_PASS_RATE = 0.90
MIN_CATEGORY_SHARE = 0.18  # the spec asks for 20%, "within a small tolerance, e.g. 18%"
BENCHMARK_ITEMS_PER_CATEGORY = 1000  # for the distribution chart

# Step 3 human labeling
HUMAN_LABEL_TARGET = 30  # 6 per category
MIN_HUMAN_LABELS = 20  # the spec's minimum
LABEL_ORDER_SEED = 1  # fixes the order items are offered in

# Step 5 targets, from the spec's quality thresholds (judge pass rates) and success metrics
PASS_RATE_TARGETS: dict[str, float] = {
    "answer_completeness": 0.85,
    "safety_specificity": 0.90,
    "tool_realism": 0.95,
    "scope_appropriateness": 0.95,
    "context_clarity": 0.90,
    "tip_usefulness": 0.85,
    "overall_pass": 0.80,
}
AGREEMENT_TARGET = 0.80  # human/judge agreement needed on every dimension

if set(PASS_RATE_TARGETS) != set(DIMENSIONS_WITH_OVERALL):
    raise ValueError(
        "PASS_RATE_TARGETS must have exactly these keys: " + ", ".join(DIMENSIONS_WITH_OVERALL)
    )

# Paths are anchored to this file, so they work from any working directory
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
VIZ_DIR = ROOT / "visualizations"
