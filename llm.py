"""Talking to the LLM: an Instructor client pointed at OpenRouter."""

import os

import instructor
from dotenv import load_dotenv
from openai import OpenAI

import config
from models import QAItem


def make_client() -> instructor.Instructor:
    """An OpenAI client aimed at OpenRouter, wrapped by Instructor."""
    load_dotenv(config.ROOT / ".env")  # copies .env entries into os.environ
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is empty. Add it to .env.")
    openai_client = OpenAI(
        base_url=config.OPENROUTER_BASE_URL,
        api_key=api_key,
        timeout=config.REQUEST_TIMEOUT_SECONDS,
    )
    # TOOLS mode: the response schema is sent as a tool the model must call
    return instructor.from_openai(openai_client, mode=instructor.Mode.TOOLS)


if __name__ == "__main__":
    # Manual check, makes one real (paid) call: .venv/bin/python llm.py
    item, completion = make_client().chat.completions.create_with_completion(
        model=config.GENERATOR_MODEL,
        temperature=config.GENERATOR_TEMPERATURE,
        response_model=QAItem,  # the reply must validate against this
        messages=[{"role": "user", "content": "Write one DIY home repair Q&A item."}],
    )
    print(item.model_dump_json(indent=2))
    usage = completion.usage
    print(f"\nmodel:  {completion.model}")
    print(f"tokens: {usage.prompt_tokens} in, {usage.completion_tokens} out")
    print(f"cost:   ${getattr(usage, 'cost', None)}")
