from __future__ import annotations

import math
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceRecord(StrictModel):
    path: str
    format: str
    sha256: str
    size_bytes: int


class VariableDomain(StrEnum):
    CONTINUOUS = "continuous"
    INTEGER = "integer"
    BINARY = "binary"


class VariableSnapshot(StrictModel):
    id: str
    index: int
    original_name: str | None = None
    lower: float | None = None
    upper: float | None = None
    objective_coefficient: float
    domain: VariableDomain = VariableDomain.CONTINUOUS


class ConstraintSnapshot(StrictModel):
    id: str
    index: int
    original_name: str | None = None
    lower: float | None = None
    upper: float | None = None
    coefficients: dict[str, float]


class ModelSnapshot(StrictModel):
    schema_version: Literal[1, 2] = 2
    source: SourceRecord
    model_name: str | None = None
    model_class: Literal["LP", "MILP"] = "LP"
    objective_id: str = "objective:main"
    objective_sense: Literal["minimize", "maximize"]
    objective_offset: float
    variables: list[VariableSnapshot]
    constraints: list[ConstraintSnapshot]
    parser_status: str
    parser_warnings: list[str] = Field(default_factory=list)

    @property
    def variable_by_id(self) -> dict[str, VariableSnapshot]:
        return {item.id: item for item in self.variables}

    @property
    def constraint_by_id(self) -> dict[str, ConstraintSnapshot]:
        return {item.id: item for item in self.constraints}

    @property
    def has_integer_variables(self) -> bool:
        return any(item.domain != VariableDomain.CONTINUOUS for item in self.variables)


class EntityMetadata(StrictModel):
    label: str | None = None
    description: str | None = None
    unit: str | None = None
    activity_unit: str | None = None
    zero_action: str | None = None
    one_action: str | None = None


class ModelMetadata(StrictModel):
    title: str | None = None
    description: str | None = None
    objective_unit: str | None = None
    assumptions: list[str] = Field(default_factory=list)


class MetadataDocument(StrictModel):
    schema_version: Literal[1]
    model: ModelMetadata = Field(default_factory=ModelMetadata)
    variables: dict[str, EntityMetadata] = Field(default_factory=dict)
    constraints: dict[str, EntityMetadata] = Field(default_factory=dict)


class ResolvedMetadata(StrictModel):
    schema_version: Literal[1] = 1
    model: ModelMetadata = Field(default_factory=ModelMetadata)
    variables: dict[str, EntityMetadata] = Field(default_factory=dict)
    constraints: dict[str, EntityMetadata] = Field(default_factory=dict)


class ExternalSolver(StrictModel):
    name: str
    version: str | None = None


class ExternalResults(StrictModel):
    schema_version: Literal[1]
    model_sha256: str
    solver: ExternalSolver
    termination: str
    objective_value: float
    variables: dict[str, float]

    @field_validator("objective_value")
    @classmethod
    def finite_objective(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("objective_value must be finite")
        return value

    @field_validator("variables")
    @classmethod
    def finite_variables(cls, value: dict[str, float]) -> dict[str, float]:
        if any(not math.isfinite(number) for number in value.values()):
            raise ValueError("external variable values must be finite")
        return value


class QuestionType(StrEnum):
    MODEL_STRUCTURE = "model_structure"
    MODEL_OVERVIEW = "model_overview"
    OBJECTIVE = "objective"
    VARIABLE_VALUE = "variable_value"
    CONSTRAINT_ACTIVITY = "constraint_activity"
    CONSTRAINT_STATUS = "constraint_status"
    INFEASIBILITY = "infeasibility"
    WHY_VALUE = "why_value"
    WHY_NOT_VALUE = "why_not_value"
    CONSTRAINTS = "constraints"
    SOLVER_OUTCOME = "solver_outcome"
    CLARIFICATION = "clarification"
    OUT_OF_SCOPE = "out_of_scope"


class Question(StrictModel):
    id: str
    type: QuestionType
    text: str
    entity: str | None = None
    target_value: float | None = None

    @model_validator(mode="after")
    def validate_question(self) -> Question:
        entity_types = {
            QuestionType.VARIABLE_VALUE,
            QuestionType.CONSTRAINT_ACTIVITY,
            QuestionType.CONSTRAINT_STATUS,
            QuestionType.WHY_VALUE,
            QuestionType.WHY_NOT_VALUE,
        }
        if self.type in entity_types and not self.entity:
            raise ValueError(f"entity is required for question type {self.type.value}")
        if self.type == QuestionType.WHY_NOT_VALUE:
            if self.target_value is None or not math.isfinite(self.target_value):
                raise ValueError("finite target_value is required for why_not_value")
        elif self.target_value is not None:
            raise ValueError("target_value is accepted only for why_not_value")
        return self


class QuestionsDocument(StrictModel):
    schema_version: Literal[1, 2]
    questions: list[Question]

    @field_validator("questions")
    @classmethod
    def unique_ids(cls, value: list[Question]) -> list[Question]:
        ids = [item.id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("question IDs must be unique")
        return value


class ValidationCheckType(StrEnum):
    EXPECTED_TERMINATION = "expected_termination"
    EXPECTED_MODEL_CLASS = "expected_model_class"
    OBJECTIVE_INTERVAL = "objective_interval"
    VARIABLE_INTERVAL = "variable_interval"
    CONSTRAINT_ACTIVITY_INTERVAL = "constraint_activity_interval"
    SCENARIO_OBJECTIVE_INTERVAL = "scenario_objective_interval"


class ScenarioVariableChange(StrictModel):
    variable: str
    fixed_value: float | None = None
    lower: float | None = None
    upper: float | None = None

    @model_validator(mode="after")
    def one_change_form(self) -> ScenarioVariableChange:
        numbers = [self.fixed_value, self.lower, self.upper]
        if all(item is None for item in numbers):
            raise ValueError("a scenario change requires fixed_value, lower, or upper")
        if self.fixed_value is not None and (self.lower is not None or self.upper is not None):
            raise ValueError("fixed_value cannot be combined with lower or upper")
        if any(item is not None and not math.isfinite(item) for item in numbers):
            raise ValueError("scenario values must be finite")
        if self.lower is not None and self.upper is not None and self.lower > self.upper:
            raise ValueError("scenario lower cannot exceed upper")
        return self


class ValidationAssertion(StrictModel):
    id: str
    type: ValidationCheckType
    description: str
    source: str
    entity: str | None = None
    expected_text: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    tolerance: float = 0.0
    scenario_changes: list[ScenarioVariableChange] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_shape(self) -> ValidationAssertion:
        if self.tolerance < 0 or not math.isfinite(self.tolerance):
            raise ValueError("validation tolerance must be a finite nonnegative number")
        interval_types = {
            ValidationCheckType.OBJECTIVE_INTERVAL,
            ValidationCheckType.VARIABLE_INTERVAL,
            ValidationCheckType.CONSTRAINT_ACTIVITY_INTERVAL,
            ValidationCheckType.SCENARIO_OBJECTIVE_INTERVAL,
        }
        if self.type in interval_types:
            if self.minimum is None and self.maximum is None:
                raise ValueError("an interval assertion requires minimum or maximum")
            if any(item is not None and not math.isfinite(item) for item in (self.minimum, self.maximum)):
                raise ValueError("validation bounds must be finite")
            if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
                raise ValueError("validation minimum cannot exceed maximum")
        if self.type in {ValidationCheckType.VARIABLE_INTERVAL, ValidationCheckType.CONSTRAINT_ACTIVITY_INTERVAL}:
            if not self.entity:
                raise ValueError(f"entity is required for {self.type.value}")
        if self.type in {ValidationCheckType.EXPECTED_TERMINATION, ValidationCheckType.EXPECTED_MODEL_CLASS}:
            if not self.expected_text:
                raise ValueError(f"expected_text is required for {self.type.value}")
        if self.type == ValidationCheckType.SCENARIO_OBJECTIVE_INTERVAL and not self.scenario_changes:
            raise ValueError("scenario_objective_interval requires scenario_changes")
        if self.type != ValidationCheckType.SCENARIO_OBJECTIVE_INTERVAL and self.scenario_changes:
            raise ValueError("scenario_changes are accepted only for scenario_objective_interval")
        return self


class ValidationDocument(StrictModel):
    schema_version: Literal[1]
    assertions: list[ValidationAssertion]

    @field_validator("assertions")
    @classmethod
    def unique_ids(cls, value: list[ValidationAssertion]) -> list[ValidationAssertion]:
        ids = [item.id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("validation assertion IDs must be unique")
        return value


class SolverOptions(StrictModel):
    threads: int = 1
    random_seed: int = 0
    time_limit_seconds: float = 30.0
    primal_feasibility_tolerance: float = 1e-7
    dual_feasibility_tolerance: float = 1e-7
    mip_feasibility_tolerance: float = 1e-6
    mip_relative_gap: float = 1e-4
    mip_absolute_gap: float = 1e-6


class SolverResult(StrictModel):
    schema_version: Literal[1, 2] = 2
    solver_name: str = "HiGHS"
    solver_version: str
    termination: Literal[
        "optimal",
        "infeasible",
        "unbounded",
        "unbounded_or_infeasible",
        "time_limit",
        "iteration_limit",
        "solution_limit",
        "objective_limit",
        "interrupted",
        "empty",
        "unknown",
        "error",
    ]
    raw_model_status: str
    run_status: str
    model_class: Literal["LP", "MILP"] = "LP"
    solution_kind: Literal["none", "incumbent", "optimal"] = "none"
    objective_value_reported: float | None = None
    variable_values: dict[str, float] | None = None
    solution_value_valid: bool = False
    basis_available: bool = False
    info: dict[str, Any] = Field(default_factory=dict)
    options: SolverOptions


class CheckResult(StrictModel):
    passed: bool
    value: float
    comparator: str
    reference: float
    residual: float
    tolerance: float


class VariableAudit(StrictModel):
    variable_id: str
    value: float
    lower_check: CheckResult | None = None
    upper_check: CheckResult | None = None
    integrality_check: CheckResult | None = None
    objective_contribution: float


class ConstraintAudit(StrictModel):
    constraint_id: str
    activity: float
    lower_slack: float | None = None
    upper_slack: float | None = None
    equality_residual: float | None = None
    lower_check: CheckResult | None = None
    upper_check: CheckResult | None = None
    violation: float
    binding_lower: bool = False
    binding_upper: bool = False


class NumericalAudit(StrictModel):
    solution_available: bool
    primal_feasible: bool | None = None
    integrality_feasible: bool | None = None
    objective_recomputed: float | None = None
    objective_check: CheckResult | None = None
    variables: list[VariableAudit] = Field(default_factory=list)
    constraints: list[ConstraintAudit] = Field(default_factory=list)
    maximum_violation: float | None = None
    maximum_integrality_violation: float | None = None


class ConflictTrial(StrictModel):
    operation: str
    removed_constraint_id: str | None = None
    active_constraint_ids: list[str]
    termination: str
    complete_feasible_witness: bool | None = None
    maximum_violation: float | None = None


class ConflictAnalysis(StrictModel):
    requested: bool
    established: bool
    retained_constraint_ids: list[str] = Field(default_factory=list)
    deletion_trace: list[ConflictTrial] = Field(default_factory=list)
    necessity_witnesses: list[ConflictTrial] = Field(default_factory=list)
    scope: str
    explanation: str


class ExternalComparison(StrictModel):
    supplied: bool
    model_hash_matches: bool | None = None
    termination_consistent: bool | None = None
    vector_complete: bool | None = None
    identifiers_resolved: bool | None = None
    primal_feasible: bool | None = None
    integrality_feasible: bool | None = None
    objective_recomputed: float | None = None
    supplied_objective_check: CheckResult | None = None
    optimum_objective_check: CheckResult | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    explanation: str


class ValidationAssessment(StrictModel):
    assertion_id: str
    status: Literal["verified", "contradicted", "unavailable"]
    explanation: str
    evidence: dict[str, Any]
    check: CheckResult | None = None
    scenario_solver_result: SolverResult | None = None
    scenario_audit: NumericalAudit | None = None


class CounterfactualClassification(StrEnum):
    VALUE_NECESSARY = "value_necessary"
    ALTERNATIVE_OPTIMUM = "alternative_optimum"
    SAME_QUALITY = "same_quality"
    WORSE_OBJECTIVE = "worse_objective"
    INFEASIBLE = "infeasible"
    INVALID_TARGET = "invalid_target"
    IMPROVED_OBJECTIVE = "improved_objective"
    INCONCLUSIVE = "inconclusive"


class CounterfactualAnalysis(StrictModel):
    question_id: str
    question_type: Literal["why_value", "why_not_value"]
    variable_id: str | None = None
    requested_target: float | None = None
    baseline_value: float | None = None
    baseline_objective: float | None = None
    classification: CounterfactualClassification
    lower_optimal_value: float | None = None
    upper_optimal_value: float | None = None
    counterfactual_objective: float | None = None
    objective_change: float | None = None
    changed_variables: dict[str, dict[str, float]] = Field(default_factory=dict)
    affected_constraints: list[str] = Field(default_factory=list)
    solver_results: list[SolverResult] = Field(default_factory=list)
    audits: list[NumericalAudit] = Field(default_factory=list)
    conflict_analysis: ConflictAnalysis | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    explanation: str
    limitations: list[str]


class SuppliedSolutionAudit(StrictModel):
    reported: ExternalResults
    status: Literal["accepted", "contradicted", "unavailable"]
    explanation: str
    resolved_values: dict[str, float] = Field(default_factory=dict)
    audit: NumericalAudit
    agrees_with_independent_optimum: bool = False


class EvidenceBundle(StrictModel):
    schema_version: Literal[1, 2] = 2
    run_id: str
    model_sha256: str
    metadata: ResolvedMetadata
    numerical_audit: NumericalAudit
    conflict_analysis: ConflictAnalysis | None = None
    external_comparison: ExternalComparison | None = None
    supplied_solution: SuppliedSolutionAudit | None = None
    independent_audit: NumericalAudit | None = None
    validation_assessments: list[ValidationAssessment] = Field(default_factory=list)
    counterfactual_analyses: list[CounterfactualAnalysis] = Field(default_factory=list)


class ClaimStatus(StrEnum):
    VERIFIED = "verified"
    CONTRADICTED = "contradicted"
    UNSUPPORTED = "unsupported"
    UNAVAILABLE = "unavailable"


class ClaimAssessment(StrictModel):
    claim_id: str
    run_id: str
    claim_type: str
    entity_ids: list[str] = Field(default_factory=list)
    specification: dict[str, Any]
    status: ClaimStatus
    explanation: str
    evidence_references: list[str]
    verification_rule_id: str
    verification_rule_version: str
    actual_checks: dict[str, Any]
    absolute_tolerance: float
    relative_tolerance: float
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str]
    question_id: str | None = None


class SectionType(StrEnum):
    PROVENANCE = "provenance"
    MODEL_OVERVIEW = "model_overview"
    SOLVER_OUTCOME = "solver_outcome"
    SOLUTION = "solution"
    CONSTRAINTS = "constraints"
    ANALYSIS = "analysis"
    VALIDATION = "validation"
    INFEASIBILITY = "infeasibility"
    EXTERNAL_RESULTS = "external_results"
    QUESTIONS = "questions"


class DetailLevel(StrEnum):
    BRIEF = "brief"
    STANDARD = "standard"
    DETAILED = "detailed"


class SectionPlan(StrictModel):
    section_type: SectionType
    claim_ids: list[str]
    detail_level: DetailLevel = DetailLevel.STANDARD
    glossary_entries: list[str] = Field(default_factory=list)


class ExplanationPlan(StrictModel):
    schema_version: Literal[1, 2] = 2
    audience: Literal["practitioner"] = "practitioner"
    sections: list[SectionPlan]


class ExplanationStance(StrEnum):
    FACT = "fact"
    LIMITATION = "limitation"
    ASSUMPTION = "assumption"
    ABSTENTION = "abstention"


class NumericMention(StrictModel):
    text: str
    value: float
    unit: str | None
    claim_id: str
    source_field: str | None = None
    semantic_role: str | None = None


class ExplanationPart(StrictModel):
    kind: Literal["text", "value", "entity", "description", "canonical"]
    text: str | None = None
    source_field: str | None = None


class ExplanationDraft(StrictModel):
    unit_id: str
    claim_id: str
    parts: list[ExplanationPart]


class ExplanationDraftDocument(StrictModel):
    schema_version: Literal[2] = 2
    audience: Literal["practitioner"] = "practitioner"
    units: list[ExplanationDraft]


class AtomicExplanationUnit(StrictModel):
    unit_id: str
    text: str
    stance: ExplanationStance
    claim_ids: list[str]
    evidence_references: list[str]
    entity_ids: list[str]
    numeric_mentions: list[NumericMention]
    assumptions: list[str]
    limitations: list[str]
    draft: ExplanationDraft | None = None


class AtomicExplanationDocument(StrictModel):
    schema_version: Literal[1] = 1
    audience: Literal["practitioner"]
    units: list[AtomicExplanationUnit]


class ReleaseDecision(StrictModel):
    unit_id: str
    accepted: bool
    reasons: list[str]


class ReleasedExplanationBundle(StrictModel):
    schema_version: Literal[1] = 1
    run_id: str
    generated_by: str
    units: list[AtomicExplanationUnit]
    decisions: list[ReleaseDecision]
    release_gate_version: str = "atomic-gate/2.2.0"


class RetrievalRecord(StrictModel):
    record_id: str
    run_id: str
    model_sha256: str
    unit_id: str
    text: str
    stance: ExplanationStance
    claim_ids: list[str]
    evidence_references: list[str]
    entity_ids: list[str]
    claim_types: list[str]
    status: Literal["verified", "limitation"]
    content_sha256: str


class RetrievalHit(StrictModel):
    record_id: str
    rank: int
    fused_score: float
    keyword_rank: int | None = None
    semantic_rank: int | None = None


class ChatAnswer(StrictModel):
    schema_version: Literal[1] = 1
    parent_run_id: str
    question: str
    routed_type: str
    retrieved_record_ids: list[str]
    explanation_units: list[AtomicExplanationUnit]
    counterfactual_triggered: bool
    abstained: bool
    limitations: list[str]
    clarification: str | None = None
    answer_source: Literal["llm", "deterministic", "deterministic_fallback", "mixed", "none"] = "none"
    outcome: Literal["answered", "partial", "clarification", "unsupported", "unavailable", "out_of_scope"] = "unavailable"
    repair_attempts: int = 0
    diagnostics: list[str] = Field(default_factory=list)


class ChatRoute(StrictModel):
    schema_version: Literal[1] = 1
    question_type: QuestionType
    entity: str | None = None
    target_value: float | None = None
    requires_analysis: bool = False

    @model_validator(mode="after")
    def validate_route(self) -> ChatRoute:
        if self.question_type in {QuestionType.WHY_VALUE, QuestionType.WHY_NOT_VALUE} and not self.entity:
            raise ValueError("counterfactual chat routes require an entity")
        if self.question_type == QuestionType.WHY_NOT_VALUE and self.target_value is None:
            raise ValueError("why_not_value chat routes require a target value")
        if self.question_type in {QuestionType.WHY_VALUE, QuestionType.WHY_NOT_VALUE} and not self.requires_analysis:
            raise ValueError("counterfactual chat routes must request typed analysis")
        return self


class ArtifactRecord(StrictModel):
    sha256: str
    size_bytes: int


class ProviderRecord(StrictModel):
    requested_provider: Literal["none", "openai"]
    requested_model: str | None = None
    used_provider: Literal["deterministic", "openai"]
    fallback_reason: str | None = None


class RunManifest(StrictModel):
    schema_version: Literal[1, 2] = 2
    run_id: str
    created_at_utc: str
    tool_version: str
    python_version: str
    code_revision: str
    run_kind: Literal["analysis", "chat", "evaluation"] = "analysis"
    parent_run_id: str | None = None
    source_inputs: dict[str, SourceRecord]
    solver_options: SolverOptions
    provider: ProviderRecord
    models: dict[str, str] = Field(default_factory=dict)
    dependencies: dict[str, str]
    artifacts: dict[str, ArtifactRecord]
