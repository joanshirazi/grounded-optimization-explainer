from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from .model_io import InputValidationError, load_model, sha256_file
from .credentials import key_status


EXPECTED_CONDITIONS = {
    "deterministic_template",
    "astra_raw",
    "astra_verified_gate",
    "luna_no_rag",
    "luna_verified_rag",
    "luna_rag_analysis_escalation",
}
EXPECTED_FAMILIES = {
    "production_planning",
    "transportation_fixed_charge",
    "diet_blending_selection",
    "capacitated_facility_location",
}


def _load_suite(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise InputValidationError(f"Could not read evaluation suite: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema_version") != 2:
        raise InputValidationError("Evaluation suite must be a schema-version-2 mapping")
    return value


def validate_suite(path: Path) -> dict[str, Any]:
    suite = _load_suite(path)
    base = path.resolve().parent
    instances = suite.get("instances")
    if not isinstance(instances, list) or not instances:
        raise InputValidationError("Evaluation suite requires a nonempty instances list")
    ids = [item.get("id") for item in instances if isinstance(item, dict)]
    if len(ids) != len(instances) or len(set(ids)) != len(ids):
        raise InputValidationError("Evaluation instance IDs must be present and unique")
    classes: list[str] = []
    question_count = 0
    families: set[str] = set()
    input_hashes: dict[str, str] = {}
    for item in instances:
        if item.get("family") not in EXPECTED_FAMILIES:
            raise InputValidationError(f"Unknown evaluation family for {item.get('id')}")
        families.add(item["family"])
        model_path = (base / item.get("model", "")).resolve()
        if not model_path.is_file():
            raise InputValidationError(f"Evaluation model is unavailable: {model_path}")
        snapshot = load_model(model_path)
        declared = item.get("model_class")
        if declared != snapshot.model_class:
            raise InputValidationError(
                f"Evaluation instance {item['id']} declares {declared}, parsed as {snapshot.model_class}"
            )
        classes.append(snapshot.model_class)
        input_hashes[item["id"]] = sha256_file(model_path)
        questions = item.get("questions")
        if not isinstance(questions, list) or len(questions) != 8:
            raise InputValidationError(f"Evaluation instance {item['id']} must contain exactly eight questions")
        question_count += len(questions)
    conditions = set(suite.get("conditions", []))
    repetitions = suite.get("repetitions")
    calibration = suite.get("calibration_questions", [])
    if suite.get("enforce_thesis_design", True):
        if len(instances) != 20 or classes.count("LP") != 10 or classes.count("MILP") != 10:
            raise InputValidationError("Thesis evaluation requires 20 instances balanced as 10 LP and 10 MILP")
        if families != EXPECTED_FAMILIES:
            raise InputValidationError("Thesis evaluation must cover all four declared optimization families")
        if question_count != 160:
            raise InputValidationError("Thesis evaluation requires 160 evaluation questions")
        if not isinstance(calibration, list) or len(calibration) != 24:
            raise InputValidationError("Thesis evaluation requires a separate 24-question calibration set")
        if conditions != EXPECTED_CONDITIONS:
            raise InputValidationError("Evaluation conditions do not match the six-condition thesis design")
        if repetitions != 3:
            raise InputValidationError("Each LLM condition must have three repetitions")
    return {
        "suite": suite,
        "suite_sha256": sha256_file(path),
        "input_hashes": input_hashes,
        "instance_count": len(instances),
        "question_count": question_count,
        "lp_count": classes.count("LP"),
        "milp_count": classes.count("MILP"),
    }


def evaluate_suite(path: Path, output_path: Path | None = None, *, phase="validate", experiment=None) -> dict[str, Any]:
    """Validate and freeze an evaluation design; never invent absent experiment outcomes.

    Expensive condition executions are intentionally separate immutable analysis/chat runs. This command records
    which configured conditions are executable in the current environment so later aggregation cannot turn missing
    API experiments into zero-error measurements.
    """
    if _load_suite_version(path) == 3:
        from . import study
        if phase == "run": return {"experiment": str(study.execute(path, experiment=experiment))}
        if phase == "score":
            if experiment is None: raise InputValidationError("Scoring requires --experiment")
            return {"results": str(study.score(path, experiment))}
        if phase == "estimate": return study.estimate(path)
        result = study.validate(path); result.pop("suite")
        return result
    if phase != "validate": raise InputValidationError("Historical v2 suites are validation-only; use the version-3 study suite")
    validated = validate_suite(path)
    suite = validated.pop("suite")
    credentials = key_status()
    api_available = bool(credentials["environment_key_present"] or credentials["encrypted_key_present"])
    condition_status: dict[str, dict[str, str]] = {}
    for condition in suite.get("conditions", []):
        if condition == "deterministic_template":
            condition_status[condition] = {"status": "ready", "reason": "No external model is required."}
        elif api_available:
            condition_status[condition] = {
                "status": "ready",
                "reason": "A local encrypted or environment credential is configured; actual access is assessed at execution.",
            }
        else:
            condition_status[condition] = {
                "status": "unavailable",
                "reason": "OPENAI_API_KEY is not set; no LLM result was imputed.",
            }
    result = {
        "schema_version": 2,
        "created_at_utc": datetime.now(UTC).isoformat(),
        **validated,
        "repetitions": suite.get("repetitions"),
        "calibration_question_count": len(suite.get("calibration_questions", [])),
        "condition_status": condition_status,
        "metrics": {
            "status": "not_computed",
            "reason": "No completed immutable condition-run records were supplied for aggregation.",
        },
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def _load_suite_version(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")).get("schema_version")
