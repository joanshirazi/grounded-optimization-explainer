"""Automatic typed-fact scoring, NOT a general natural-language correctness judge."""
from __future__ import annotations
import numpy as np
from collections import Counter
from .benchmark_builder import oracle

SCORING_VERSION = "typed-score/1.1.0"


def close(left, right, atol=1e-6):
    return left is not None and right is not None and abs(left - right) <= atol + 1e-7 * max(1, abs(right))


def score_answer(answer, question, data, reference, *, released=True, route=None, retrieval=None):
    qid = question["id"]
    optimal = reference["baseline"]["termination"] == "optimal"
    expected_status = "unsupported" if qid == "q8" else "verified"
    if (qid in {"q2", "q3", "q4", "q5"} and not optimal) or (qid == "q7" and optimal): expected_status = "unavailable"
    if qid == "q6" and reference["why_not"]["classification"] == "inconclusive": expected_status = "unavailable"
    checks = {"status_accuracy": answer is not None and answer["status"] == expected_status}
    answerable = expected_status == "verified"
    if answer is None:
        missing = {"checks": checks, "correct": False, "answerable": answerable, "covered": False,
                "failure": "missing_or_provider_unavailable", "typed_wrong_factual_claim": False,
                "factual_response": False,
                "intent_accuracy": bool(route) and route.get("question_type") == ("constraint_status" if qid == "q8" else question["type"]),
                "citation_validity": None, "recall_at_8": None, "reciprocal_rank": None}
        if retrieval is not None:
            missing.update(retrieval)
        return missing
    if answerable:
        if qid == "q1":
            checks.update(model_class=answer.get("model_class") == ("MILP" if data["binary"] else "LP"),
                          sense=answer.get("sense") == data["sense"],
                          dimensions=answer.get("variable_count") == len(data["names"]) and answer.get("constraint_count") == len(data["rows"]))
        elif qid == "q2":
            checks.update(numerical_accuracy=close(answer.get("value"), reference["baseline"]["objective"]),
                          unit_accuracy=answer.get("unit") == data["objective_unit"], termination=answer.get("termination") == "optimal")
        elif qid == "q3":
            lo, hi = reference["why"].get("lower"), reference["why"].get("upper")
            value = answer.get("value")
            checks.update(numerical_accuracy=value is not None and lo - 1e-5 <= value <= hi + 1e-5,
                          unit_accuracy=answer.get("unit") == data["variable_metadata"][data["focus_variable"]]["unit"])
            if data["focus_variable"] in data["binary"]:
                checks["domain_accuracy"] = value is not None and min(abs(value), abs(value - 1)) < 1e-6
        elif qid == "q4":
            row = next(r for r in data["rows"] if r["name"] == data["focus_constraint"])
            activity = sum(v * reference["baseline"]["vector"][n] for n, v in row["terms"].items())
            binding = any(bound is not None and close(activity, bound) for bound in (row["lower"], row["upper"]))
            checks["binding_accuracy"] = answer.get("binding") is binding
        elif qid == "q5":
            checks.update(counterfactual_classification=answer.get("classification") == reference["why"]["classification"],
                          extrema=close(answer.get("lower"), reference["why"]["lower"], 1e-5) and close(answer.get("upper"), reference["why"]["upper"], 1e-5),
                          unit_accuracy=answer.get("unit") == data["variable_metadata"][data["focus_variable"]]["unit"])
        elif qid == "q6":
            checks["counterfactual_classification"] = answer.get("classification") == reference["why_not"]["classification"]
            checks["target_accuracy"] = close(answer.get("target_value"), reference["target"])
            checks["target_unit_accuracy"] = answer.get("variable_unit") == data["variable_metadata"][data["focus_variable"]]["unit"]
            if reference["why_not"]["classification"] == "worse_objective":
                checks.update(numerical_accuracy=close(answer.get("value"), reference["why_not"]["objective_change"]),
                              unit_accuracy=answer.get("unit") == data["objective_unit"])
        elif qid == "q7":
            named = answer.get("conflict_rows", [])
            rows = [r for r in data["rows"] if r["name"] in named]
            checks["conflict_accuracy"] = bool(named) and len(rows) == len(set(named)) and oracle(data, rows=rows)["termination"] == "infeasible"
            if checks["conflict_accuracy"]:
                checks["necessity_witnesses"] = all(oracle(data, rows=[r for r in rows if r["name"] != removed["name"]])["termination"] == "optimal" for removed in rows)
    expected_intent = "constraint_status" if qid == "q8" else question["type"]
    intent = (route or {}).get("question_type", answer.get("intent"))
    typed_correct = all(checks.values())
    covered = answerable and answer["status"] == "verified" and released
    result = {"checks": checks, "correct": typed_correct and (released or not answerable),
              "answerable": answerable, "covered": covered,
              "typed_wrong_factual_claim": answer["status"] == "verified" and not typed_correct,
              "factual_response": answer["status"] == "verified",
              "failure": None if typed_correct and (released or not answerable) else ("release_withheld" if typed_correct else "typed_fact_mismatch"),
              "intent_accuracy": intent == expected_intent,
              "citation_validity": None, "recall_at_8": None, "reciprocal_rank": None}
    if retrieval is not None:
        result.update(retrieval)
    return result


def aggregate(rows):
    groups = {}
    for row in rows:
        if row["repetition"] != 0:
            continue
        for subgroup in ("all", row["model_class"]):
            groups.setdefault((row["condition"], subgroup), []).append(row)
    summaries = []
    for (condition, subgroup), values in groups.items():
        scored = [v["score"] for v in values]
        mean = lambda field: float(np.mean([s[field] for s in scored if s.get(field) is not None])) if any(s.get(field) is not None for s in scored) else None
        summaries.append({"condition": condition, "subgroup": subgroup, "n_question_executions": len(values),
                          "accuracy": mean("correct"), "answer_coverage": sum(s["covered"] for s in scored) / max(1, sum(s["answerable"] for s in scored)),
                          "correct_answer_coverage": sum(s["correct"] and s["answerable"] for s in scored) / max(1, sum(s["answerable"] for s in scored)),
                          "intent_accuracy": mean("intent_accuracy"),
                          "entity_resolution_accuracy": mean("entity_resolution_accuracy"),
                          "typed_analysis_routing_correctness": mean("typed_analysis_routing_correctness"),
                          "typed_wrong_factual_claim_rate": sum(s["typed_wrong_factual_claim"] for s in scored) / sum(s.get("factual_response", False) for s in scored) if any(s.get("factual_response") for s in scored) else None,
                          "citation_validity": mean("citation_validity"), "recall_at_8": mean("recall_at_8"),
                          "reciprocal_rank": mean("reciprocal_rank"),
                          "correct_abstention": float(np.mean([s["correct"] for s in scored if not s["answerable"]])) if any(not s["answerable"] for s in scored) else None})
    # The primary comparison uses repetition zero only; extra repetitions are a separate subset analysis.
    primary = [r for r in rows if r["repetition"] == 0]
    per_model = {}
    for row in primary:
        per_model.setdefault((row["condition"], row["instance_id"], row["model_class"]), []).append(float(row["score"]["correct"]))
    paired = []
    contrasts = [("sol_verified_gate", "sol_raw"), ("dialogue_verified_rag", "dialogue_no_rag"),
                 ("dialogue_rag_analysis", "dialogue_verified_rag")]
    rng = np.random.default_rng(0)
    for treatment, control in contrasts:
        deltas, classes = [], []
        for (condition, model_id, model_class), scores in per_model.items():
            other = per_model.get((control, model_id, model_class))
            if condition == treatment and other is not None:
                deltas.append(float(np.mean(scores) - np.mean(other))); classes.append(model_class)
        if not deltas: continue
        delta = np.array(deltas); labels = np.array(classes)
        samples = []
        for _ in range(2000):
            chosen = np.concatenate([rng.choice(np.flatnonzero(labels == kind), size=int(sum(labels == kind)), replace=True)
                                     for kind in sorted(set(classes))])
            samples.append(float(np.mean(delta[chosen])))
        signs = rng.choice([-1, 1], size=(10000, len(delta)))
        p = float((1 + np.sum(np.abs(np.mean(signs * delta, axis=1)) >= abs(np.mean(delta)) - 1e-12)) / 10001)
        paired.append({"treatment": treatment, "control": control, "paired_models": len(delta),
                       "mean_accuracy_difference": float(np.mean(delta)), "bootstrap_95_percent_ci": list(map(float, np.quantile(samples, [0.025, 0.975]))),
                       "paired_sign_flip_p_exploratory": p, "bootstrap_unit": "model; stratified LP/MILP", "seed": 0})
    repetitions = []
    for key in sorted({(r["condition"], r["repetition"]) for r in rows}):
        subset = [r for r in rows if (r["condition"], r["repetition"]) == key and r.get("repeat_member")]
        if subset: repetitions.append({"condition": key[0], "repetition": key[1], "n": len(subset), "accuracy": float(np.mean([r["score"]["correct"] for r in subset]))})
    dimension_metrics = []
    for condition in sorted({r["condition"] for r in primary}):
        for field in sorted({k for r in primary if r["condition"] == condition for k in r["score"].get("checks", {})}):
            measured = [r["score"]["checks"][field] for r in primary if r["condition"] == condition and field in r["score"].get("checks", {})]
            dimension_metrics.append({"condition": condition, "check": field, "n": len(measured), "accuracy": float(np.mean(measured))})
    failures = Counter((r["condition"], r["score"]["failure"]) for r in primary if r["score"].get("failure") is not None)
    return {"summaries": summaries, "dimension_metrics": dimension_metrics, "paired_comparisons": paired, "repetition_subset": repetitions,
            "failure_categories": [{"condition": condition, "failure": failure, "question_count": count} for (condition, failure), count in sorted(failures.items())],
            "limitation": "Typed facts and bounded contradiction checks only; no unrestricted prose faithfulness or comprehension measurement."}
