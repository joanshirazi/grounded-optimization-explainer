from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .chat import ask_run
from .evaluation import evaluate_suite
from .model_io import InputValidationError
from .pipeline import run_pipeline, verify_run
from .credentials import check_models, configure_key, key_status
from .llm_runtime import BudgetLedger, load_config
from .pilot import reassess_pilot, run_pilot


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m grounded_explainer")
    subcommands = parser.add_subparsers(dest="command", required=True)

    run = subcommands.add_parser("run", help="Solve and explain a linear LP/MILP model")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--metadata", type=Path)
    run.add_argument("--validation", type=Path)
    run.add_argument("--external-results", type=Path)
    run.add_argument("--questions", type=Path)
    run.add_argument("--audience", choices=["practitioner"], default="practitioner")
    run.add_argument("--mode", choices=["ai", "deterministic"], default="ai")
    run.add_argument("--llm-config", type=Path)
    run.add_argument("--generation-model", choices=["gpt-6.1-sol", "gpt-6-sol"])

    capture = subcommands.add_parser("capture-solution", help="Save a HiGHS solution as an uploadable JSON record")
    capture.add_argument("--model", type=Path, required=True)
    capture.add_argument("--output", type=Path, required=True)

    ask = subcommands.add_parser("ask", help="Ask one grounded question about an immutable run")
    ask.add_argument("run", type=Path)
    ask.add_argument("--question", required=True)
    ask.add_argument("--mode", choices=["ai", "deterministic"], default="ai")
    ask.add_argument("--llm-config", type=Path)
    ask.add_argument("--previous-turn", type=Path)

    chat = subcommands.add_parser("chat", help="Start a local grounded dialogue over an immutable run")
    chat.add_argument("run", type=Path)
    chat.add_argument("--mode", choices=["ai", "deterministic"], default="ai")
    chat.add_argument("--llm-config", type=Path)

    auth = subcommands.add_parser("auth", help="Configure a Windows-user-encrypted local OpenAI key")
    auth.add_argument("action", choices=["set", "status", "check"])
    auth.add_argument("--gui", action="store_true", help="Use a local masked credential-entry window")

    budget = subcommands.add_parser("budget", help="Inspect the cumulative local API spending cap")
    budget.add_argument("--llm-config", type=Path)

    pilot = subcommands.add_parser("pilot", help="Run the historical calibration pilot under the configured cumulative cap")
    pilot.add_argument("--suite", type=Path, default=Path(__file__).resolve().parents[2] / "benchmarks/pilot/sol_luna.yaml")
    pilot.add_argument("--mode", choices=["ai", "deterministic"], default="ai")
    pilot.add_argument("--llm-config", type=Path)

    reassess = subcommands.add_parser("reassess-pilot", help="Recheck frozen pilot responses without API calls")
    reassess.add_argument("run", type=Path)

    verify = subcommands.add_parser("verify", help="Verify an immutable recorded run")
    verify.add_argument("run", type=Path)
    prepare = subcommands.add_parser('prepare', help='Create a current local explanation view without re-solving or paid generation')
    prepare.add_argument('run', type=Path)

    evaluate = subcommands.add_parser("evaluate", help="Execute a versioned evaluation suite")
    evaluate.add_argument("--suite", type=Path, required=True)
    evaluate.add_argument("--output", type=Path)
    evaluate.add_argument("--phase", choices=["validate", "estimate", "run", "score"], default="validate")
    evaluate.add_argument("--experiment", type=Path)
    subcommands.add_parser("ui", help="Start the localhost-only Streamlit demonstration")
    return parser


def _print_answer(run_dir: Path) -> None:
    print(f"Created immutable chat run: {run_dir}")
    print((run_dir / "answer.md").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "capture-solution":
            from .model_io import load_model
            from .pipeline import _write_json
            from .schemas import ExternalResults, ExternalSolver, SolverOptions
            from .solver import solve_model

            model = load_model(args.model)
            result, audit = solve_model(model, SolverOptions())
            if (not result.variable_values or not audit.primal_feasible or audit.integrality_feasible is False
                    or not audit.objective_check or not audit.objective_check.passed):
                raise ValueError(f"No audited feasible solution to export (HiGHS status {result.termination}).")
            output = ExternalResults(
                schema_version=1, model_sha256=model.source.sha256,
                solver=ExternalSolver(name=result.solver_name, version=result.solver_version),
                termination=result.termination, objective_value=result.objective_value_reported,
                variables=result.variable_values,
            )
            _write_json(args.output, output)
            print(f"Saved solver result: {args.output}")
            return 0
        if args.command == 'prepare':
            from .views import prepare_analysis_view
            print(prepare_analysis_view(args.run))
            return 0
        if args.command == "ui":
            import subprocess
            app = Path(__file__).with_name("ui_app.py")
            os.environ.setdefault("GROUNDED_EXPLAINER_RETRIEVAL", "tokens")
            return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app),
                                    "--server.address=127.0.0.1", "--server.port=8501", "--server.headless=true",
                                    "--browser.gatherUsageStats=false"])
        if args.command == "auth":
            if args.action == "set":
                configure_key(gui=args.gui)
            elif args.action == "check":
                print(json.dumps(check_models(load_config()), indent=2))
            else:
                print(json.dumps(key_status(), indent=2))
            return 0
        if args.command == "budget":
            print(json.dumps(BudgetLedger(load_config(args.llm_config)).summary(), indent=2))
            return 0
        if args.command == "pilot":
            result = run_pilot(args.suite, mode=args.mode, config=load_config(args.llm_config))
            print(f"Pilot result: {result / 'results.md'}")
            print((result / "results.md").read_text(encoding="utf-8"))
            return 0
        if args.command == "reassess-pilot":
            result = reassess_pilot(args.run)
            print(f"Frozen-response reassessment: {result / 'results.md'}")
            return 0
        if args.command == "run":
            os.environ.setdefault("GROUNDED_EXPLAINER_RETRIEVAL", "tokens")
            config = load_config(args.llm_config)
            if args.generation_model:
                config = config.model_copy(update={"generation_model": args.generation_model})
            run_dir = run_pipeline(
                model_path=args.model,
                metadata_path=args.metadata,
                validation_path=args.validation,
                external_results_path=args.external_results,
                questions_path=args.questions,
                audience=args.audience,
                mode=args.mode,
                build_retrieval_index=True,
                llm_config=config,
            )
            print(f"Created immutable run: {run_dir}")
            print(f"Grounded report: {run_dir / 'report.md'}")
            return 0
        if args.command == "ask":
            from .conversation import ask_conversation
            _print_answer(ask_conversation(args.run, args.question, previous_turn=args.previous_turn,
                                          mode=args.mode, llm_config=load_config(args.llm_config)))
            return 0
        if args.command == "chat":
            from .conversation import ask_conversation
            previous = None
            print("Grounded chat. Enter a question, or type 'exit'.")
            while True:
                try:
                    question = input("> ").strip()
                except EOFError:
                    break
                if question.casefold() in {"exit", "quit"}:
                    break
                if question:
                    previous = ask_conversation(args.run, question, previous_turn=previous,
                                               mode=args.mode, llm_config=load_config(args.llm_config))
                    _print_answer(previous)
            return 0
        if args.command == "evaluate":
            result = evaluate_suite(args.suite, output_path=args.output, phase=args.phase, experiment=args.experiment)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        result = verify_run(args.run)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (InputValidationError, ValueError, RuntimeError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
