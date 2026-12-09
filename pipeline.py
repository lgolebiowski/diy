"""Command line for the pipeline. Run `python pipeline.py --help` for the options."""

import argparse
import logging
from collections import Counter

import config
import storage
from gate import failure_reasons, gate_run
from generate import GenerationError, generate_run
from labeling import export_labels, run_session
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
        gate = record.gate
        dropped = f"  [dropped: {', '.join(gate.failed_checks)}]" if gate and not gate.passed else ""
        print(f"{record.trace_id}: {problem}{dropped}")
    counts = Counter(record.category for record in records)
    invalid = sum(record.item is None for record in records)
    retried = sum(bool(r.item) and (r.attempts or 0) > 1 for r in records)
    print(
        f"\n{len(records)} records: {invalid} invalid, {retried} valid only after retries"
    )
    for category in config.CATEGORIES:
        print(f"  {category}: {counts[category]}")
    gate_results = [r.gate for r in records if r.gate]
    if gate_results:
        passed = sum(g.passed for g in gate_results)
        print(f"gate: {passed} passed, {len(gate_results) - passed} dropped")
    else:
        print("gate: not run yet")
    human = sum(record.human_label is not None for record in records)
    print(f"human labels: {human} (minimum {config.MIN_HUMAN_LABELS}, target {config.HUMAN_LABEL_TARGET})")


def export_command(run: str) -> None:
    labels = export_labels(run)
    print(f"Exported {len(labels)} human labels to {storage.human_labels_path(run)}")
    if len(labels) < config.MIN_HUMAN_LABELS:
        print(f"Note: the spec needs at least {config.MIN_HUMAN_LABELS}. Continue with: python pipeline.py label --run {run}")


def gate_command(run: str) -> None:
    report, summary = gate_run(run)
    print(summary)
    print(f"\nSaved the gate results in {storage.traces_path(run)} and the report in {storage.gate_report_path(run)}")
    if not report.batch_passed:
        reasons = "\n".join(f"  - {reason}" for reason in failure_reasons(report))
        raise SystemExit(
            f"Error: batch '{run}' failed the gate:\n{reasons}\n"
            "Do not label this run. Change the prompt or the model and regenerate Step 1."
        )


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

    gate = commands.add_parser("gate", help="check a saved run and write the results (free)")
    gate.add_argument("--run", required=True)

    label = commands.add_parser("label", help="label items by hand (free)")
    label.add_argument("--run", required=True)
    label.add_argument("--redo", metavar="ID", help="label this one item again")

    export = commands.add_parser("export-labels", help="write the human labels to a JSON file (free)")
    export.add_argument("--run", required=True)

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
        elif args.command == "gate":
            gate_command(args.run)
        elif args.command == "label":
            run_session(args.run, args.redo)
        elif args.command == "export-labels":
            export_command(args.run)
        else:
            show_run(args.run, args.id)
    except GenerationError as error:
        raise SystemExit(
            f"Error: {error}\nSaved items are kept: add --resume to continue."
        )
    except KeyboardInterrupt:
        if args.command == "label":
            raise SystemExit(f"\nInterrupted. Saved labels are kept: python pipeline.py label --run {args.run}")
        raise SystemExit(
            "\nInterrupted. Saved items are kept: add --resume to continue."
        )
    except (FileExistsError, FileNotFoundError, ValueError) as error:
        raise SystemExit(f"Error: {error}")


if __name__ == "__main__":
    main()
