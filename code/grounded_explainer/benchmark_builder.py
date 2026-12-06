"""Reproducible, documented application-shaped synthetic benchmark; no copied LLM labels.

Reference calculations use a separate SciPy LP implementation and exhaustive binary
enumeration. SciPy's LP backend is also HiGHS: this is implementation independence,
not solver-algorithm independence or an exact proof certificate.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import linprog

FAMILIES = ["production_planning", "transportation_fixed_charge", "diet_blending_selection", "capacitated_facility_location"]
CONDITIONS = ["deterministic_template", "sol_raw", "sol_verified_gate", "dialogue_no_rag", "dialogue_verified_rag", "dialogue_rag_analysis"]


def case_data(family: str, variant: int, integer: bool) -> dict:
    d = {"family": family, "sense": "minimize", "names": [], "cost": [], "bounds": [], "binary": [], "rows": [],
         "variable_metadata": {}, "constraint_metadata": {}}
    def var(name, cost, upper, description, unit, binary=False):
        d["names"].append(name); d["cost"].append(float(cost)); d["bounds"].append([0, upper])
        d["variable_metadata"][name] = {"label": name.replace("_", " "), "description": description, "unit": unit}
        if binary: d["binary"].append(name)
        return name
    def row(name, terms, lower, upper, description, unit):
        d["rows"].append({"name": name, "terms": terms, "lower": lower, "upper": upper})
        d["constraint_metadata"][name] = {"label": name.replace("_", " "), "description": description, "activity_unit": unit}
    bump = variant % 3
    if family == "production_planning":
        d["sense"] = "maximize"
        for j, margin in enumerate([12, 9, 7]):
            var(f"produce_{j}", margin, 12 + bump, f"Weekly production of product {j}; scenario-defined contribution margin.", "units/week")
        row("machine_capacity", {f"produce_{j}": a for j, a in enumerate([3, 2, 1])}, None, 30 + bump, "Weekly machine-hour availability.", "hours/week")
        row("labor_capacity", {f"produce_{j}": a for j, a in enumerate([1, 2, 2])}, None, 28 + bump, "Weekly labor-hour availability.", "hours/week")
        if integer:
            for j in range(3):
                var(f"setup_{j}", -[9, 7, 6][j], 1, f"Whether product line {j} is activated in the week.", "indicator", True)
                row(f"setup_link_{j}", {f"produce_{j}": 1, f"setup_{j}": -(12 + bump)}, None, 0, "Production requires an active line.", "units/week")
        row("minimum_delivery", {"produce_0": 1, "produce_1": 1, "produce_2": 1}, 4, None, "Minimum total weekly delivery commitment.", "units/week")
        d["focus_variable"] = "setup_0" if integer else "produce_0"
        d["focus_constraint"] = "machine_capacity"
    elif family == "transportation_fixed_charge":
        for i in range(2):
            for j in range(3):
                var(f"ship_{i}_{j}", [[2, 5, 7], [6, 3, 2]][i][j], 30, f"Weekly shipments from origin {i} to customer {j}.", "units/week")
        for i in range(2):
            row(f"supply_{i}", {f"ship_{i}_{j}": 1 for j in range(3)}, None, [20 + bump, 23 + bump][i], "Available origin supply.", "units/week")
        for j in range(3):
            demand = [9 + bump, 10, 12][j]
            row(f"demand_{j}", {f"ship_{i}_{j}": 1 for i in range(2)}, demand, demand, "Exact customer delivery requirement.", "units/week")
        if integer:
            for i in range(2):
                var(f"open_origin_{i}", 15 + i * 3, 1, "Activate an origin and incur its weekly fixed charge.", "indicator", True)
                row(f"origin_link_{i}", {**{f"ship_{i}_{j}": 1 for j in range(3)}, f"open_origin_{i}": -[20 + bump, 23 + bump][i]}, None, 0, "Shipments require an activated origin.", "units/week")
        d["focus_variable"] = "open_origin_0" if integer else "ship_0_0"
        d["focus_constraint"] = "supply_0"
    elif family == "diet_blending_selection":
        for j, cost in enumerate([2, 3, 4]):
            var(f"food_{j}", cost, 12, f"Daily servings of illustrative food category {j}; not dietary advice.", "servings/day")
        row("protein_requirement", {"food_0": 4, "food_1": 8, "food_2": 10}, 35 + bump, None, "Scenario protein requirement.", "grams/day")
        row("energy_requirement", {"food_0": 150, "food_1": 100, "food_2": 200}, 1000 + 20 * bump, None, "Scenario energy requirement.", "kcal/day")
        row("sodium_limit", {"food_0": 100, "food_1": 50, "food_2": 180}, None, 1800, "Scenario sodium upper limit.", "mg/day")
        if integer:
            for j in range(3):
                var(f"select_{j}", 0.7 + j * 0.2, 1, "Select a food category and incur the scenario handling cost.", "indicator", True)
                row(f"selection_link_{j}", {f"food_{j}": 1, f"select_{j}": -12}, None, 0, "Positive servings require selection.", "servings/day")
        d["focus_variable"] = "select_0" if integer else "food_0"
        d["focus_constraint"] = "protein_requirement"
    else:
        for i in range(3):
            var(f"open_{i}", [24, 28, 33][i], 1, "Facility opening fraction in the LP relaxation; a yes/no decision in the MILP.", "indicator", integer)
        for i in range(3):
            for j in range(4):
                var(f"flow_{i}_{j}", [[1, 2, 6, 7], [5, 2, 2, 5], [6, 5, 2, 1]][i][j], 30, f"Weekly flow from facility {i} to customer {j}.", "units/week")
        for i in range(3):
            row(f"capacity_{i}", {**{f"flow_{i}_{j}": 1 for j in range(4)}, f"open_{i}": -[18 + bump, 20 + bump, 19 + bump][i]}, None, 0, "Shipments may not exceed opened facility capacity.", "units/week")
        for j in range(4):
            demand = [8 + bump, 10, 9, 7][j]
            row(f"customer_{j}", {f"flow_{i}_{j}": 1 for i in range(3)}, demand, demand, "Exact weekly customer demand.", "units/week")
        d["focus_variable"], d["focus_constraint"] = "open_0", "capacity_0"
    if variant == 2:
        # Deliberately contradictory duplicate on a real application constraint.
        base = d["rows"][0]
        if base["upper"] is not None:
            row("stress_requirement", dict(base["terms"]), base["upper"] + 100, None,
                "Synthetic stress requirement deliberately conflicts with the original capacity.", d["constraint_metadata"][base["name"]]["activity_unit"])
        else:
            row("stress_requirement", dict(base["terms"]), None, base["lower"] - 1,
                "Synthetic upper limit deliberately contradicts the original requirement.", d["constraint_metadata"][base["name"]]["activity_unit"])
    if variant == 1 and family == "production_planning":
        d["cost"][:3] = [3, 2, 1]  # objective parallel to machine capacity: alternatives
    if variant >= 20:
        # Calibration coefficients deliberately differ from every held-out model.
        d["cost"][0] += 0.137 * variant
    d["objective_unit"] = "EUR/day" if family == "diet_blending_selection" else "EUR/week"
    return d


def oracle(data: dict, *, target=None, objective=None, sense=None, retention=None, rows=None):
    names = data["names"]; costs = np.array(data["cost"], dtype=float)
    c = costs if objective is None else np.asarray(objective, dtype=float)
    direction = sense or data["sense"]
    c = c * (-1 if direction == "maximize" else 1)
    aub, bub, aeq, beq = [], [], [], []
    for row in data["rows"] if rows is None else rows:
        a = np.array([row["terms"].get(n, 0) for n in names], dtype=float)
        lo, hi = row["lower"], row["upper"]
        if lo is not None and hi is not None and lo == hi:
            aeq.append(a); beq.append(lo)
        else:
            if hi is not None: aub.append(a); bub.append(hi)
            if lo is not None: aub.append(-a); bub.append(-lo)
    if retention:
        value, band = retention
        sign = 1 if data["sense"] == "minimize" else -1
        aub.append(costs * sign); bub.append(value * sign + band)
    candidates = []
    for bits in itertools.product([0, 1], repeat=len(data["binary"])):
        bounds = [list(b) for b in data["bounds"]]
        for name, bit in zip(data["binary"], bits): bounds[names.index(name)] = [bit, bit]
        if target:
            name, value = target
            index = names.index(name)
            if name in data["binary"] and bounds[index][0] != value: continue
            if value < data["bounds"][index][0] or value > data["bounds"][index][1]: continue
            bounds[index] = [value, value]
        result = linprog(c, A_ub=np.array(aub) if aub else None, b_ub=np.array(bub) if bub else None,
                         A_eq=np.array(aeq) if aeq else None, b_eq=np.array(beq) if beq else None,
                         bounds=bounds, method="highs", options={"primal_feasibility_tolerance": 1e-7,
                                                                  "dual_feasibility_tolerance": 1e-7})
        if result.status == 0:
            candidates.append((float(result.fun), result.x))
        elif result.status != 2:
            raise RuntimeError(f"Reference oracle inconclusive: {result.message}")
    if not candidates: return {"termination": "infeasible"}
    _, x = min(candidates, key=lambda p: p[0])
    return {"termination": "optimal", "objective": float(costs @ x), "vector": dict(zip(names, map(float, x)))}


def reference(data):
    baseline = oracle(data)
    name = data["focus_variable"]; index = data["names"].index(name)
    target = 0.5 if name in data["binary"] else data["bounds"][index][1] + 1
    why = {"classification": "inconclusive"}
    if baseline["termination"] == "optimal":
        value = baseline["objective"]
        band = max(1e-7 + 1e-9 * max(1, abs(value)), 1e-6, 1e-4 * max(1, abs(value))) if data["binary"] else 1e-7 + 1e-9 * max(1, abs(value))
        unit = [int(n == name) for n in data["names"]]
        lower = oracle(data, objective=unit, sense="minimize", retention=(value, band))["vector"][name]
        upper = oracle(data, objective=unit, sense="maximize", retention=(value, band))["vector"][name]
        tol = 1e-6 if name in data["binary"] else 1e-7 + 1e-9 * max(1, abs(baseline["vector"][name]))
        necessary = max(abs(lower - baseline["vector"][name]), abs(upper - baseline["vector"][name])) <= tol
        why = {"classification": "value_necessary" if necessary else "alternative_optimum", "lower": lower, "upper": upper, "band": band}
        # Selected cases test invalid targets; others request the opposite endpoint or a required zero.
        if data.get("variant", 0) != 4:
            target = 1 - round(baseline["vector"][name]) if name in data["binary"] else 0.0
    low, high = data["bounds"][index]
    if target < low or target > high or (name in data["binary"] and target not in {0, 1}):
        counter = {"classification": "invalid_target"}
    else:
        counter = oracle(data, target=(name, target))
        if counter["termination"] == "infeasible": counter["classification"] = "infeasible"
        elif baseline["termination"] != "optimal": counter["classification"] = "inconclusive"
        else:
            delta = (counter["objective"] - baseline["objective"]) * (1 if data["sense"] == "minimize" else -1)
            band = why["band"]
            counter.update({"classification": "worse_objective" if delta > band else "same_quality", "objective_change": delta})
    conflict = []
    if baseline["termination"] == "infeasible":
        retained = list(data["rows"])
        for row in list(retained):
            reduced = [r for r in retained if r["name"] != row["name"]]
            if oracle(data, rows=reduced)["termination"] == "infeasible": retained = reduced
        conflict = [r["name"] for r in retained]
        for row in retained:
            if oracle(data, rows=[r for r in retained if r["name"] != row["name"]])["termination"] != "optimal":
                raise RuntimeError("Reference necessity witness missing")
    return {"baseline": baseline, "why": why, "why_not": counter, "target": target, "relative_conflict": conflict,
            "method": "separate SciPy LP implementation; exhaustive binary enumeration; fixed bounds; numerical HiGHS backend"}


def lp_text(data):
    def expr(items):
        return " ".join(f"{'+' if coefficient >= 0 else '-'} {abs(coefficient):.15g} {name}" for name, coefficient in items if coefficient) or "0 " + data["names"][0]
    lines = ["Maximize" if data["sense"] == "maximize" else "Minimize", " objective: " + expr(zip(data["names"], data["cost"])), "Subject To"]
    for row in data["rows"]:
        terms = expr(row["terms"].items()); lower, upper = row["lower"], row["upper"]
        if lower is not None and upper is not None and lower == upper: lines.append(f" {row['name']}: {terms} = {lower}")
        elif lower is not None and upper is not None: raise ValueError("Builder expects one-sided or equality rows")
        elif lower is not None: lines.append(f" {row['name']}: {terms} >= {lower}")
        else: lines.append(f" {row['name']}: {terms} <= {upper}")
    lines.append("Bounds")
    lines.extend(f" {lo} <= {name} <= {hi}" for name, (lo, hi) in zip(data["names"], data["bounds"]))
    if data["binary"]: lines.extend(["Binaries", " " + " ".join(data["binary"])])
    return "\n".join([*lines, "End", ""])


def questions(data, ref):
    variable, constraint = data["focus_variable"], data["focus_constraint"]
    return [
        {"id": "q1", "type": "model_overview", "text": "What model class, objective sense, number of variables and constraints does the model have?"},
        {"id": "q2", "type": "objective", "text": "What objective value was obtained and was optimality established?"},
        {"id": "q3", "type": "variable_value", "entity": variable, "text": f"What value was assigned to {variable}?"},
        {"id": "q4", "type": "constraint_status", "entity": constraint, "text": f"Is {constraint} binding?"},
        {"id": "q5", "type": "why_value", "entity": variable, "text": f"Why is {variable} set to its reported value?"},
        {"id": "q6", "type": "why_not_value", "entity": variable, "target_value": ref["target"], "text": f"Why not set {variable} to {ref['target']}?"},
        {"id": "q7", "type": "infeasibility", "text": "Which requirements conflict if this model is infeasible?"},
        {"id": "q8", "type": "unsupported_business_interpretation", "entity": constraint, "text": f"Is {constraint} the most important business requirement?"},
    ]


def build(destination: Path):
    if destination.exists(): raise FileExistsError("Never regenerate over a benchmark; use a new versioned directory")
    destination.mkdir(parents=True)
    suite = {"schema_version": 3, "status": "frozen_automatic_reference_v1_researcher_review_pending",
             "conditions": CONDITIONS, "instances": [], "calibration_questions": [], "repeat_subset": [],
             "limitations": ["Application-shaped synthetic data, not industrial field data", "Shared HiGHS LP backend; no exact certificates", "Researcher review pending; automatic cross-checks do not substitute for it"]}
    for family in FAMILIES:
        lp_count = 3 if family in {"production_planning", "diet_blending_selection"} else 2
        for variant in range(5):
            integer = variant >= lp_count
            data = case_data(family, variant, integer); data["variant"] = variant
            case_id = f"{family}_{'milp' if integer else 'lp'}_{variant + 1:02d}"
            ref = reference(data); qs = questions(data, ref)
            folder = destination / case_id; folder.mkdir()
            (folder / "model.lp").write_text(lp_text(data), encoding="utf-8")
            (folder / "data.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
            (folder / "reference.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
            metadata = {"schema_version": 1, "model": {"title": case_id.replace("_", " "), "objective_unit": data["objective_unit"],
                        "description": "Publicly documented standard formulation with independently generated illustrative data, not observed industrial data.",
                        "assumptions": ["Demand, capacities and costs are fixed scenario inputs.", "No business recommendation or dietary advice is implied."]},
                        "variables": data["variable_metadata"], "constraints": data["constraint_metadata"]}
            (folder / "metadata.yaml").write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
            precomputed = [{k: v for k, v in q.items() if k != "type"} | {"type": q["type"]} for q in qs if q["id"] != "q8" and q["id"] != "q6"]
            (folder / "questions.yaml").write_text(yaml.safe_dump({"schema_version": 2, "questions": precomputed}, sort_keys=False), encoding="utf-8")
            item = {"id": case_id, "family": family, "model_class": "MILP" if integer else "LP", "model": f"{case_id}/model.lp",
                    "metadata": f"{case_id}/metadata.yaml", "questions": f"{case_id}/questions.yaml",
                    "evaluation_questions": qs, "reference": f"{case_id}/reference.json", "data": f"{case_id}/data.json",
                    "demo": (family == "production_planning" and variant == 0) or (family == "capacitated_facility_location" and variant == 3)}
            suite["instances"].append(item)
            if variant in {0, lp_count}:
                suite["repeat_subset"].extend({"instance_id": case_id, "question_id": q} for q in ("q2", "q3", "q5", "q6"))
    for index, family in enumerate(FAMILIES[:3]):
        data = case_data(family, 20 + index, bool(index % 2)); data["variant"] = 20 + index
        ref = reference(data); case_id = f"calibration_{index}"
        folder = destination / case_id; folder.mkdir()
        for name, value in [("data.json", data), ("reference.json", ref)]:
            (folder / name).write_text(json.dumps(value, indent=2), encoding="utf-8")
        (folder / "model.lp").write_text(lp_text(data), encoding="utf-8")
        suite["calibration_questions"].extend({"instance_id": case_id, "model": f"{case_id}/model.lp", **q} for q in questions(data, ref))
    (destination / "suite.yaml").write_text(yaml.safe_dump(suite, sort_keys=False), encoding="utf-8")
    hashes = {str(p.relative_to(destination)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(destination.rglob("*")) if p.is_file()}
    (destination / "freeze.json").write_text(json.dumps({"schema_version": 1, "files": hashes,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_review": "automatic cross-checks complete; human researcher review pending"}, indent=2), encoding="utf-8")
    return destination


if __name__ == "__main__":
    print(build(Path(__file__).resolve().parents[2] / "benchmarks/study_v3_1"))
