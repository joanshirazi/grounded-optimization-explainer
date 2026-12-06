# Evidence policy for Topic #4

This policy applies to code, explanations, papers, demonstrations, presentations and future experiments. Verification is conditional on the supplied model, data, source version, solver behavior and numerical tolerances. It does not validate the model against reality.

## Status contract

| Status | Required justification |
| --- | --- |
| Verified | Identify evidence and entities, relevant values, an explicit rule and a successful comparison within stated tolerances. |
| Contradicted | Identify conflicting evidence, the failed comparison and a supported correction when available. |
| Unsupported | State what evidence exists, why the proposed inference does not follow, and what criterion or further analysis would be needed. |
| Unavailable | Record the missing input, failed operation, integrity problem or capability absent from the actual execution. |

Each assessment includes a typed claim specification, its deterministically rendered sentence, run identifier, status, explanation, evidence references, verification rule, actual check results, tolerances and limitations. Unsupported and unavailable claims may appear only as explicitly rejected/unassessed examples, never as established facts.

## Numerical evidence

- When a solver result is supplied, audit that uploaded vector before using it as the explanation and scenario baseline. Record the supplied termination as attributed text. Preserve the independent HiGHS status and comparison separately. Equal objectives can accompany different feasible decisions. A failed upload withholds supplied-solution claims while keeping the independent audit available for inspection.

- Preserve component identifiers, parameter values, bounds, source descriptions, units where known, assumptions and solver termination. Mark unspecified units explicitly; do not infer food quantities from spending variables.
- Compute numerical facts through code and solver interfaces. Independently recompute linear activities, objective contributions and residuals. Check both variable bounds and constraints.
- Continuous, integer and binary variable domains are admitted for linear models. Independently check integer and binary values against the recorded MIP feasibility tolerance. Reject unsupported nonlinear, quadratic, SOS, semicontinuous and semi-integer structure.
- Clear initialized or stale variable values before solving. Only an accepted solution from the current execution may support solution claims. A time limit, unknown status or failure is not an optimum or proof of infeasibility.
- Current comparison threshold: `1e-7 + 1e-9 * max(abs(relevant values))`. HiGHS primal and dual feasibility options are `1e-7`. State that numerical checks are approximate.
- For MILP, record the incumbent objective, dual bound, relative gap, absolute gap tolerance, node count and maximum integrality violation when available. A feasible incumbent is not an optimum. Any optimality-dependent claim is unavailable unless the recorded termination and gap policy support it.
- An omitted variable may be completed only if it is absent from all active expressions. Label the constructed coordinate, choose it using its recorded bounds, and independently check the entire witness. Never attribute that coordinate to the solver.
- Binding means a finite row bound is attained within tolerance. It does not establish importance, causality or a nonzero shadow price.
- Deletion filtering retains all variable bounds and original variable domains as background. An irreducibility claim requires an infeasible retained subsystem and a feasible, residual- and integrality-checked witness after deleting each retained row. Withhold that claim if any required re-solve is inconclusive. This is not a smallest conflict, a unique root cause or a full IIS over both rows and removable bounds/domains.
- A solver-reported infeasibility result is numerical solver evidence. The current implementation does not export or validate exact Farkas certificates. Do not call it a formal mathematical proof independent of the solver.
- Recommendations require domain judgment. An allowed mathematical relaxation is not automatically a permissible real-world action. Current code does not recommend repairs.
- Dual/reduced-cost interpretations require an LP solution, explicit sign conventions, units, degeneracy caveats and a valid local range. None are extracted in this baseline.
- Never transfer LP dual, reduced-cost or local sensitivity interpretations to a MILP optimum. An LP relaxation must be a separate, explicitly labelled analysis.
- A `why_value` explanation tests whether a reported value can vary among solutions retaining the recorded optimum within tolerance. A `why_not_value` explanation fixes the requested target and re-solves while allowing every other variable to change. These are model-conditional counterfactual results, not real-world causal explanations.

## Integrity and provenance

### Evidence-bound drafts (version 4)

New provider outputs are typed explanation drafts rather than model-authored numerical annotations. Literal connecting prose cannot contain digits or replace referenced values. Code resolves numerical fields, units, entity labels and attributed descriptions from the current run's claim catalogue, and attaches required evidence, assumptions and limitations. Registered canonical sentences are a deterministic alternative. Replay recompiles the saved draft and rejects changes to its resulting text or annotations. This does not prove arbitrary connecting prose semantically correct; bounded sense, direction, entity, status and classification checks remain necessary.

A rejected output permits at most one bounded repair with the same evidence catalogue. Accepted units survive a failed repair. Missing credentials, refusals, provider failures, timeouts and exhausted budget do not initiate repair. Completed responses with invalid schemas may receive the one repair. Every attempt and unknown reservation counts toward the same cumulative project envelope. Clearly label deterministic fallback and mixed answers; never count a fallback as successful AI generation. Record answer source/outcome separately from mathematical claim status.

Model descriptions and units are attributed supplied context. Missing semantic metadata must not suppress independently available mathematical definitions. A verified context claim establishes that the supplied text was recorded, not that its business interpretation is true. Unavailable requested solution facts cannot be answered by substituting an objective definition.

Historical reports, evidence, indexes and release rules stay unchanged. Explicit local preparation creates a new derived explanation view with parent hashes and unchanged mathematical evidence; it neither repeats the solver execution nor calls a paid provider. Merely opening records or resuming a session makes no paid request.

The completion phase has one cumulative $5 application envelope, including every historical phase and unknown-outcome reservation. Phase identifiers must not reset the envelope. Verified mathematical fact cards are distinct from LLM paraphrases passing bounded registered checks. Version 3 numeric assertions identify an exact claim-specification field and semantic role; matching an unrelated audit number is insufficient. Automatic prose-challenge scores measure only their specified contradictions, not unrestricted prose faithfulness.

API credentials must never appear in source, chat messages, manifests, logs, reports or evidence records. Use a process environment credential or Windows-user-encrypted local storage. Record requested and returned model IDs, token usage, latency, and estimated cost before parsing/release so rejected output still counts toward the budget. All application requests share the approved cumulative project envelope; an unknown outcome retains its maximum reservation. Cost estimates do not establish a real API account balance.

Record benchmark SHA-256, pinned repository revision, Python/dependency versions and local code revision. A run's evidence is canonical JSON hashed separately in its manifest. Claims must reference the same run and an appropriate existing evidence location. Altered evidence, broken references and mismatched identifiers cannot yield verified.

The digest detects changes relative to a trusted manifest. It is not a digital signature and cannot defend against an attacker replacing both manifest and evidence, compromised code, or a dishonest solver. Store executions once and never modify them after capture. Keep early development runs as historical records, clearly excluded from meeting results when superseded.

## Literature and communication

Cite exact paper versions and source pages/tables. Distinguish authors' findings, our interpretation and our hypotheses. Do not transfer reported accuracy across versions, models, datasets or tasks. Two papers from the same system lineage are not independent replications.

LLM output is restricted to structured, atomic explanation units with allowlisted claim and evidence references. A deterministic release gate validates identifiers, statuses, numerical mentions, units and required limitations before prose can enter a grounded report or retrieval index. Unsupported prose is omitted or explicitly presented as a limitation or abstention. Schema adherence and tested safeguards do not establish a universal hallucination-free guarantee for unrestricted language.

Retrieval is scoped to immutable artifacts from the selected model run. Metadata filters are applied before lexical or semantic ranking. Retrieved content does not inherit truth merely because it was retrieved: every factual answer must retain the underlying claim and evidence references, and a question requiring a new counterfactual must trigger a new recorded solve rather than be answered from model intuition.

The application validates Luna's structured route against the selected model and the actual question before selecting evidence, reusing an analysis or initiating a solve. A solver action requires one resolved variable and, for a target re-solve, an exact target or a deterministic translation from an audited baseline or an explicit binary-action metadata mapping. Clarification and scope-decline turns retain their route and reason in the run record.
