"""Command line for the pipeline. Run `python pipeline.py --help` for the options."""

import argparse
import logging
from collections import Counter

import config
import storage
from generate import GenerationError, generate_run
from llm import make_client
from prompts import GENERATOR_PROMPTS


def show_run(run: str, trace_id: str | None) -> None:
    records = storage.load_traces(storage.traces_path(run))
    if trace_id is not None:
        for record in records:
            if record.trace_id == trace_id:
                print(record.model_dump_json(indent=2, exclude={"raw_response"}))
                return
        raise ValueError(f"Run '{run}' has no record '{trace_id}'")

    for record in records:
        if record.item:
            problem = record.item.equipment_problem
        else:
            reason = record.error or "no reason saved"
            problem = f"INVALID: {reason.splitlines()[0]}"
        print(f"{record.trace_id}: {problem}")
    counts = Counter(record.category for record in records)
    invalid = sum(record.item is None for record in records)
    retried = sum(bool(r.item) and (r.attempts or 0) > 1 for r in records)
    print(
        f"\n{len(records)} records: {invalid} invalid, {retried} valid only after retries"
    )
    for category in config.CATEGORIES:
        print(f"  {category}: {counts[category]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="DIY repair synthetic data pipeline")
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="create items (paid LLM calls)")
    generate.add_argument("--run", required=True, help="folder name under data/")
    generate.add_argument(
        "--variant", default="baseline", choices=list(GENERATOR_PROMPTS)
    )
    generate.add_argument("--per-category", type=int, default=config.ITEMS_PER_CATEGORY)
    generate.add_argument(
        "--resume",
        action="store_true",
        help="continue an existing run, same setup only",
    )

    show = commands.add_parser("show", help="print saved items (free)")
    show.add_argument("--run", required=True)
    show.add_argument("--id", help="print this one record in full")

    args = parser.parse_args()
    # Instructor logs every failure itself; we print one message of our own instead
    logging.getLogger("instructor").setLevel(logging.CRITICAL)
    # Inner functions raise; this is the one place errors are turned into messages
    try:
        if args.command == "generate":
            generate_run(
                make_client(), args.run, args.variant, args.per_category, args.resume
            )
        else:
            show_run(args.run, args.id)
    except GenerationError as error:
        raise SystemExit(
            f"Error: {error}\nSaved items are kept: add --resume to continue."
        )
    except KeyboardInterrupt:
        raise SystemExit(
            "\nInterrupted. Saved items are kept: add --resume to continue."
        )
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
