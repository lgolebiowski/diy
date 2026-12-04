"""Prompts for the generator (Step 1).

Rule: once a run has used a template, don't edit it. Add a new variant instead,
so every result can be traced back to the exact words that produced it.
"""

from models import Category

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


if __name__ == "__main__":
    # Free preview of what would be sent to the LLM: no network, no cost
    example_category: Category = "plumbing_repair"
    example_topic = CATEGORY_TOPICS[example_category][0]
    for message in build_messages("baseline", example_category, example_topic):
        print(f"--- {message['role']} ---\n{message['content']}\n")
