"""Prompts for the generator (Step 1) and the judge (Step 4).

Rule: once a run has used a template, don't edit it. Add a new variant instead,
so every result can be traced back to the exact words that produced it.
"""

import sys

from models import Category, TraceRecord

GENERATOR_PROMPTS: dict[str, dict[str, str]] = {
    # The starting point we measure against. Deliberately plain: no quality rules.
    "baseline": {
        "system": (
            "You are a helpful home repair assistant. "
            "You write question-and-answer examples about DIY home repair."
        ),
        "user": (
            "Write one DIY repair Q&A example.\n"
            "Category: {category}\n"
            "Topic: {topic}\n"
            "The question should sound like a real homeowner asking for help, "
            "and the answer should help them fix the problem."
        ),
    },
}

# judge_v1 is a frozen copy of the human rubric in labeling.py, with the same rules
_JUDGE_V1_SYSTEM = """You are an expert reviewer of DIY home-repair guidance. You score one question-and-answer item on six quality dimensions. Each score is 1 (pass) or 0 (fail).

Rules:
- Judge each dimension on its own: one failure does not change the others.
- Judge each dimension only on the fields named for it.
- There is no skip. If you are truly unsure, score 0.
- First write brief reasoning that names every dimension that fails and why. Then give the six scores.

D1 answer_completeness (judged on: answer)
  Pass: The answer names what is needed, gives the concrete stages in order, and includes the safety warning and a useful tip.
  Fail: It stops short, skips a key stage, is vague ('check the part and replace it'), or gives technically wrong instructions.

D2 safety_specificity (judged on: safety_info)
  Pass: It names the hazard of this repair and the precaution to take. A generic phrase inside a longer, specific warning is fine.
  Fail: Only generic phrases ('be careful', 'use caution', 'stay safe'), a precaution without its hazard, or a hazard without a precaution.

D3 tool_realism (judged on: tools_required)
  Pass: Every tool is something a typical homeowner owns or could buy at a general hardware store for under $50. A cheap but uncommon tool (voltage tester, stud finder) is fine.
  Fail: Any professional, specialty or trade-only tool.

D4 scope_appropriateness (judged on: the whole item)
  Pass: The repair is within realistic DIY capability, or it needs a professional and the answer says so clearly. Calling a professional for a simple repair is not a failure.
  Fail: Amateur instructions for work that needs a professional (gas lines, panel work), or a professional warning that is buried or vague.

D5 context_clarity (judged on: question, answer and equipment_problem)
  Pass: The question and answer give enough context to understand the problem, and the answer directly addresses the specific equipment_problem.
  Fail: The answer is about a related but different problem, or you cannot tell what is broken.

D6 tip_usefulness (judged on: tips, compared with the steps)
  Pass: At least one tip gives non-obvious, task-specific advice that adds value beyond the steps. A weak tip next to a useful one is fine.
  Fail: Every tip restates a step or is generic encouragement."""

JUDGE_PROMPTS: dict[str, dict[str, str]] = {
    "judge_v1": {
        "system": _JUDGE_V1_SYSTEM,
        "user": "Score this item.\n\n{item}",
    },
}

# Topics stop the model from repeating the same few jobs. Each category has 12,
# matching config.ITEMS_PER_CATEGORY, so every item can have its own.
CATEGORY_TOPICS: dict[Category, tuple[str, ...]] = {
    "appliance_repair": (
        "refrigerator cooling",
        "refrigerator leaking",
        "refrigerator ice maker or water dispenser",
        "washing machine drainage",
        "washing machine noise or vibration",
        "washing machine not starting",
        "dryer heating",
        "dryer drum or noise",
        "dishwasher cleaning performance",
        "dishwasher leaking or not draining",
        "oven heating",
        "oven door or seal",
    ),
    "plumbing_repair": (
        "running toilet",
        "toilet clog",
        "leak at the base of a toilet",
        "dripping faucet",
        "clogged sink drain",
        "clogged shower or tub drain",
        "leaking pipe joint",
        "leak under the kitchen sink",
        "low water pressure at a fixture",
        "showerhead replacement or repair",
        "outdoor hose bib",
        "frozen pipe",
    ),
    # Spec: safe homeowner-level electrical work only
    "electrical_repair": (
        "outlet replacement",
        "loose outlet",
        "GFCI outlet that keeps tripping",
        "light switch replacement",
        "dimmer switch installation",
        "three-way switch problem",
        "ceiling light fixture installation",
        "flickering light",
        "ceiling fan wobble or pull chain",
        "doorbell not ringing",
        "lamp cord or plug repair",
        "circuit breaker that keeps tripping",
    ),
    "hvac_maintenance": (
        "air filter change",
        "thermostat not responding",
        "thermostat replacement",
        "supply and return vent cleaning",
        "weak airflow from one room's vent",
        "AC not cooling well",
        "AC condensate drain line",
        "outdoor condenser coil cleaning",
        "window air conditioner upkeep",
        "furnace not turning on",
        "radiator that stays cold",
        "whole-house humidifier pad",
    ),
    "general_home_repair": (
        "hole in drywall",
        "drywall crack",
        "sticking interior door",
        "door latch that does not catch",
        "torn window screen",
        "drafty window",
        "squeaky floor",
        "cracked floor tile",
        "scratched wood or laminate floor",
        "loose stair tread",
        "loose cabinet hinge",
        "baseboard or trim repair",
    ),
}


def build_messages(
    variant: str, category: Category, topic: str
) -> list[dict[str, str]]:
    if variant not in GENERATOR_PROMPTS:
        available = ", ".join(GENERATOR_PROMPTS)
        raise ValueError(f"Unknown prompt variant '{variant}'. Available: {available}")
    if category not in CATEGORY_TOPICS:
        available = ", ".join(CATEGORY_TOPICS)
        raise ValueError(f"Unknown category '{category}'. Available: {available}")
    template = GENERATOR_PROMPTS[variant]
    user_prompt = template["user"].format(
        category=category.replace("_", " "),
        topic=topic,
    )
    return [
        {"role": "system", "content": template["system"]},
        {"role": "user", "content": user_prompt},
    ]


def _item_text(record: TraceRecord) -> str:
    # The same layout the human reviewer sees. Shared by every judge version
    item = record.item
    if item is None:
        raise ValueError(f"Record '{record.trace_id}' has no item to judge")
    return "\n".join(
        [
            f"Category: {record.category}",
            "",
            f"QUESTION: {item.question}",
            "",
            f"ANSWER: {item.answer}",
            "",
            f"EQUIPMENT PROBLEM: {item.equipment_problem}",
            "",
            "TOOLS REQUIRED:",
            *(f"  - {tool}" for tool in item.tools_required),
            "",
            "STEPS:",
            *(f"  [{number}] {step}" for number, step in enumerate(item.steps, start=1)),
            "",
            f"SAFETY INFO: {item.safety_info}",
            "",
            "TIPS:",
            *(f"  - {tip}" for tip in item.tips),
        ]
    )


def build_judge_messages(version: str, record: TraceRecord) -> list[dict[str, str]]:
    if version not in JUDGE_PROMPTS:
        available = ", ".join(JUDGE_PROMPTS)
        raise ValueError(f"Unknown judge prompt version '{version}'. Available: {available}")
    template = JUDGE_PROMPTS[version]
    return [
        {"role": "system", "content": template["system"]},
        {"role": "user", "content": template["user"].format(item=_item_text(record))},
    ]


if __name__ == "__main__":
    # Free preview of what would be sent to the LLM: no network, no cost.
    # Generator: python prompts.py    Judge: python prompts.py judge [run]
    if len(sys.argv) > 1 and sys.argv[1] == "judge":
        import storage  # only needed here, so the prompts stay free of file access

        run = sys.argv[2] if len(sys.argv) > 2 else "baseline"
        first = next(r for r in storage.load_traces(storage.traces_path(run)) if r.item)
        for message in build_judge_messages("judge_v1", first):
            print(f"--- {message['role']} ---\n{message['content']}\n")
        raise SystemExit
    example_category: Category = "plumbing_repair"
    example_topic = CATEGORY_TOPICS[example_category][0]
    for message in build_messages("baseline", example_category, example_topic):
        print(f"--- {message['role']} ---\n{message['content']}\n")
