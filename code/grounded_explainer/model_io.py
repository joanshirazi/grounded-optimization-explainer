from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, TypeVar

import highspy
import yaml
from pydantic import BaseModel, ValidationError

from .schemas import (
    ConstraintSnapshot,
    EntityMetadata,
    ExternalResults,
    MetadataDocument,
    ModelSnapshot,
    QuestionsDocument,
    ResolvedMetadata,
    SourceRecord,
    ValidationDocument,
    VariableDomain,
    VariableSnapshot,
)


class InputValidationError(ValueError):
    """Raised when an input cannot be admitted to the grounded pipeline."""


T = TypeVar("T", bound=BaseModel)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_record(path: Path, format_name: str) -> SourceRecord:
    resolved = path.resolve()
    return SourceRecord(
        path=str(resolved),
        format=format_name,
        sha256=sha256_file(resolved),
        size_bytes=resolved.stat().st_size,
    )


def _load_document(path: Path, schema: type[T]) -> T:
    try:
        if path.suffix.lower() in {".yaml", ".yml"}:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        else:
            raw = json.loads(path.read_text(encoding="utf-8"))
        return schema.model_validate(raw)
    except (OSError, json.JSONDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise InputValidationError(f"Invalid {path.name}: {exc}") from exc


def load_metadata_document(path: Path) -> MetadataDocument:
    return _load_document(path, MetadataDocument)


def load_external_results(path: Path) -> ExternalResults:
    return _load_document(path, ExternalResults)


def load_questions(path: Path) -> QuestionsDocument:
    return _load_document(path, QuestionsDocument)


def load_validation_document(path: Path) -> ValidationDocument:
    return _load_document(path, ValidationDocument)


def _normal_name(value: str) -> str | None:
    stripped = value.strip()
    return stripped or None


def _finite(number: float, label: str) -> float:
    value = float(number)
    if not math.isfinite(value):
        raise InputValidationError(f"Nonfinite coefficient in {label}")
    return value


def _bound(number: float, infinity: float, label: str) -> float | None:
    value = float(number)
    if math.isnan(value):
        raise InputValidationError(f"NaN bound in {label}")
    if math.isinf(value) or abs(value) >= infinity:
        return None
    return value


def load_model(path: Path) -> ModelSnapshot:
    suffix = path.suffix.lower()
    if suffix not in {".lp", ".mps"}:
        raise InputValidationError("Public model input must use .lp or .mps")
    if not path.is_file():
        raise InputValidationError(f"Model file does not exist: {path}")

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    read_status = highs.readModel(str(path.resolve()))
    if read_status == highspy.HighsStatus.kError:
        raise InputValidationError("HiGHS could not parse the model")
    model = highs.getModel()
    lp = model.lp_

    if model.hessian_.dim_ or len(model.hessian_.value_):
        raise InputValidationError("Quadratic objectives are outside linear LP/MILP scope")
    if lp.num_col_ <= 0:
        raise InputValidationError("The model has no variables")

    raw_domains = list(lp.integrality_)
    if raw_domains and len(raw_domains) != lp.num_col_:
        raise InputValidationError("HiGHS returned an incomplete variable-domain vector")
    if not raw_domains:
        raw_domains = [highspy.HighsVarType.kContinuous] * lp.num_col_
    unsupported = {
        highspy.HighsVarType.kSemiContinuous: "semicontinuous",
        highspy.HighsVarType.kSemiInteger: "semi-integer",
        highspy.HighsVarType.kImplicitInteger: "implicit-integer",
    }
    for kind in raw_domains:
        if kind in unsupported:
            raise InputValidationError(f"Unsupported {unsupported[kind]} variable domain")
        if kind not in {highspy.HighsVarType.kContinuous, highspy.HighsVarType.kInteger}:
            raise InputValidationError(f"Unsupported variable domain: {kind}")

    infinity = float(highs.getInfinity())
    raw_col_names = list(lp.col_names_)
    raw_row_names = list(lp.row_names_)
    col_names = [
        _normal_name(raw_col_names[index]) if index < len(raw_col_names) else None
        for index in range(lp.num_col_)
    ]
    row_names = [
        _normal_name(raw_row_names[index]) if index < len(raw_row_names) else None
        for index in range(lp.num_row_)
    ]

    variables: list[VariableSnapshot] = []
    for index in range(lp.num_col_):
        lower = _bound(lp.col_lower_[index], infinity, f"column {index} lower")
        upper = _bound(lp.col_upper_[index], infinity, f"column {index} upper")
        raw_domain = raw_domains[index]
        if raw_domain == highspy.HighsVarType.kContinuous:
            domain = VariableDomain.CONTINUOUS
        elif lower == 0.0 and upper == 1.0:
            domain = VariableDomain.BINARY
        else:
            domain = VariableDomain.INTEGER
        variables.append(
            VariableSnapshot(
                id=f"var:{index + 1:04d}",
                index=index,
                original_name=col_names[index],
                lower=lower,
                upper=upper,
                objective_coefficient=_finite(lp.col_cost_[index], f"objective column {index}"),
                domain=domain,
            )
        )

    constraints: list[ConstraintSnapshot] = []
    for index in range(lp.num_row_):
        entry_status, indices, values = highs.getRowEntries(index)
        if entry_status == highspy.HighsStatus.kError:
            raise InputValidationError(f"Unable to read sparse entries for row {index}")
        terms: dict[str, float] = {}
        for col_index, coefficient in zip(indices.tolist(), values.tolist(), strict=True):
            terms[variables[int(col_index)].id] = _finite(coefficient, f"matrix row {index}")
        constraints.append(
            ConstraintSnapshot(
                id=f"row:{index + 1:04d}",
                index=index,
                original_name=row_names[index],
                lower=_bound(lp.row_lower_[index], infinity, f"row {index} lower"),
                upper=_bound(lp.row_upper_[index], infinity, f"row {index} upper"),
                coefficients=terms,
            )
        )

    sense = "minimize" if lp.sense_ == highspy.ObjSense.kMinimize else "maximize"
    parser_warnings = ["HiGHS returned a warning while parsing"] if read_status == highspy.HighsStatus.kWarning else []
    return ModelSnapshot(
        source=source_record(path, suffix[1:]),
        model_name=_normal_name(lp.model_name_),
        model_class=(
            "MILP" if any(item.domain != VariableDomain.CONTINUOUS for item in variables) else "LP"
        ),
        objective_sense=sense,
        objective_offset=_finite(lp.offset_, "objective offset"),
        variables=variables,
        constraints=constraints,
        parser_status=read_status.name,
        parser_warnings=parser_warnings,
    )


def _identifier_index(items: list[Any]) -> tuple[dict[str, str], set[str]]:
    counts = Counter(item.original_name for item in items if item.original_name)
    mapping = {item.id: item.id for item in items}
    ambiguous = {name for name, count in counts.items() if count > 1}
    for item in items:
        if item.original_name and counts[item.original_name] == 1:
            mapping[item.original_name] = item.id
    return mapping, ambiguous


def resolve_identifier(reference: str, items: list[Any], kind: str) -> str:
    mapping, ambiguous = _identifier_index(items)
    if reference in ambiguous:
        raise InputValidationError(f"Ambiguous {kind} identifier: {reference}")
    if reference not in mapping:
        raise InputValidationError(f"Unknown {kind} identifier: {reference}")
    return mapping[reference]


def try_resolve_identifier(reference: str, items: list[Any]) -> tuple[str | None, str | None]:
    try:
        return resolve_identifier(reference, items, "entity"), None
    except InputValidationError as exc:
        return None, str(exc)


def resolve_metadata(document: MetadataDocument | None, snapshot: ModelSnapshot) -> ResolvedMetadata:
    if document is None:
        return ResolvedMetadata()
    variables: dict[str, EntityMetadata] = {}
    constraints: dict[str, EntityMetadata] = {}
    for reference, metadata in document.variables.items():
        stable_id = resolve_identifier(reference, snapshot.variables, "variable metadata")
        if stable_id in variables:
            raise InputValidationError(f"Duplicate variable metadata target: {stable_id}")
        variables[stable_id] = metadata
    for reference, metadata in document.constraints.items():
        stable_id = resolve_identifier(reference, snapshot.constraints, "constraint metadata")
        if stable_id in constraints:
            raise InputValidationError(f"Duplicate constraint metadata target: {stable_id}")
        constraints[stable_id] = metadata
    return ResolvedMetadata(model=document.model, variables=variables, constraints=constraints)


def resolve_external_vector(results: ExternalResults, snapshot: ModelSnapshot) -> tuple[dict[str, float], list[str]]:
    resolved: dict[str, float] = {}
    errors: list[str] = []
    for reference, value in results.variables.items():
        try:
            stable_id = resolve_identifier(reference, snapshot.variables, "external variable")
        except InputValidationError as exc:
            errors.append(str(exc))
            continue
        if stable_id in resolved:
            errors.append(f"Duplicate external value target: {stable_id}")
        else:
            resolved[stable_id] = value
    return resolved, errors
