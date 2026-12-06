"""Compile evidence references, not model-authored numeric annotations, into prose.

Literal prose still receives bounded semantic checks; this is not a general truth prover.
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from .reporting import _fact_text
from .schemas import (AtomicExplanationDocument, AtomicExplanationUnit, ClaimStatus, ExplanationDraft,
                      ExplanationDraftDocument, ExplanationPart, ExplanationStance, NumericMention)
from .semantics import numeric_fields

DRAFT_INSTRUCTIONS = (
    "Return ExplanationDraftDocument schema version 2. Write short atomic practitioner explanations, one claim per unit. "
    "Each unit selects a supplied claim_id and ordered parts. Use kind=text for connecting prose, with text set and source_field=null. "
    "NEVER put numerical assertions, quantities, entity names or supplied descriptions in literal prose. "
    "Use kind=value with source_field copied from numeric_fields (text=null); the application inserts the exact value and unit. "
    "Use kind=entity with source_field=specification.name, specification.label, or specification.variable_id (for counterfactuals). "
    "Use kind=description to quote specification.description or specification.title as supplied context, not validated reality. "
    "Use kind=canonical (both text and source_field null) when the registered complete sentence is preferable, "
    "especially for equations, complex constraints, or limitations. A canonical part must be the only part in its unit. "
    "Do not calculate or infer purpose from names. No importance, recommendations, business causality or stronger optimality claims. "
    "Assumptions, limitations, entities and evidence citations are attached by the application. "
    "For overview questions cover supplied purpose, structure and objective before component examples. "
    "Use no markdown tables. Empty units means abstention."
)


def canonical_text(claim, *, legacy=False):
    """Deterministic templates use only claim fields (no unrecorded model context)."""
    spec = claim.specification
    if claim.status != ClaimStatus.VERIFIED:
        return claim.explanation
    variable_ids = set(spec.get('coefficients', {})) | {i for i in claim.entity_ids if i.startswith('var:')}
    row_ids = set(spec.get('constraint_ids', [])) | {i for i in claim.entity_ids if i.startswith('row:')}
    primary = claim.entity_ids[0] if claim.entity_ids else None
    variables = {i: SimpleNamespace(original_name=(spec.get('name') if (i in claim.entity_ids if legacy else i == primary) else None)) for i in variable_ids}
    rows = {i: SimpleNamespace(original_name=(spec.get('name') if (i in claim.entity_ids if legacy else i == primary) else None)) for i in row_ids}
    meta = SimpleNamespace(label=spec.get('label'))
    snapshot = SimpleNamespace(variable_by_id=variables, constraint_by_id=rows)
    metadata = SimpleNamespace(variables={i: meta for i in variables if legacy or i == primary}, constraints={i: meta for i in rows if legacy or i == primary})
    try:
        text = _fact_text(claim, snapshot, metadata)
    except (ValueError, KeyError):
        text = claim.explanation
    return text.rsplit(' [claim `', 1)[0]


def compile_draft(draft: ExplanationDraft, claim, run_id, *, revision='4.2.0'):
    if claim.run_id != run_id or draft.claim_id != claim.claim_id:
        raise ValueError('Unknown or cross-run draft claim')
    if not draft.parts:
        raise ValueError('Empty explanation draft')
    canonical = any(p.kind == 'canonical' for p in draft.parts)
    if canonical and (len(draft.parts) != 1 or draft.parts[0].text is not None or draft.parts[0].source_field is not None):
        raise ValueError('Canonical draft must contain only the registered sentence')
    text_parts, mentions = [], []
    fields = {f['source_field']: f for f in numeric_fields(claim)}
    for part in draft.parts:
        if part.kind == 'canonical':
            text_parts.append(canonical_text(claim, legacy=revision == '4.0.0'))
        elif part.kind == 'text':
            if part.source_field is not None or part.text is None:
                raise ValueError('Literal text cannot carry an evidence field')
            # Identifier text is also forbidden: use typed entity references, even for customer0.
            if re.search(r'\d', part.text):
                raise ValueError('Literal prose contains a number or digit-bearing identifier; use typed references')
            supplied_units = {str(claim.specification.get(k) or '') for k in ('unit', 'variable_unit', 'objective_unit')}
            for unit in re.findall(r'\b(?:EUR|USD|GBP|JPY|CHF|CAD|AUD|CNY)(?:/[A-Za-z]+)?\b', part.text):
                if unit not in supplied_units:
                    raise ValueError('Literal prose introduces an unrecorded currency unit')
            for name in (claim.specification.get('name'), claim.specification.get('label')):
                if name and re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', part.text, re.I):
                    raise ValueError('Entity identity must use a typed entity reference')
            text_parts.append(part.text)
        else:
            if part.text is not None:
                raise ValueError('Evidence reference cannot supply replacement text')
            field = part.source_field
            if part.kind == 'value':
                if field not in fields:
                    raise ValueError('Unknown numerical evidence field')
                f = fields[field]
                token = format(f['value'], '.10g')
                tolerance = claim.absolute_tolerance + claim.relative_tolerance * max(1., abs(f['value']))
                if abs(float(token) - f['value']) > tolerance:
                    token = format(f['value'], '.17g')
                text_parts.append(token + (f" {f['unit']}" if f['unit'] else ''))
                mentions.append(NumericMention(text=token, value=f['value'], unit=f['unit'], claim_id=claim.claim_id,
                                               source_field=field, semantic_role=f['semantic_role']))
            else:
                allowed = {'specification.name', 'specification.label'} if part.kind == 'entity' else {'specification.description', 'specification.title'}
                if part.kind == 'entity' and revision == '4.2.0' and claim.specification.get('variable_id') in claim.entity_ids:
                    allowed.add('specification.variable_id')
                if field not in allowed or not claim.specification.get(field.split('.')[-1]):
                    raise ValueError('Missing or non-allowlisted semantic evidence field')
                value = claim.specification[field.split('.')[-1]]
                text_parts.append(str(value) if part.kind == 'entity' else f'Supplied context: “{value}”')
    stance = ExplanationStance.FACT if claim.status == ClaimStatus.VERIFIED else ExplanationStance.ABSTENTION
    text = ''
    for piece in text_parts:
        if (revision == '4.2.0' and text and piece and not text[-1].isspace() and not piece[0].isspace()
                and piece[0] not in '.,;:!?)]}' and text[-1] not in '([{“'):
            text += ' '
        text += piece
    return AtomicExplanationUnit(unit_id=draft.unit_id, text=text, stance=stance,
                                 claim_ids=[claim.claim_id], evidence_references=list(claim.evidence_references),
                                 entity_ids=list(claim.entity_ids), numeric_mentions=mentions,
                                 assumptions=list(claim.assumptions), limitations=list(claim.limitations), draft=draft)


def compile_document(document, claims, run_id):
    catalogue = {c.claim_id: c for c in claims}
    units, failures = [], []
    for draft in document.units:
        try:
            if draft.claim_id not in catalogue:
                raise ValueError('Unknown draft claim ID')
            units.append(compile_draft(draft, catalogue[draft.claim_id], run_id))
        except ValueError as exc:
            failures.append({'unit_id': draft.unit_id, 'accepted': False, 'reasons': [str(exc)]})
    return AtomicExplanationDocument(audience=document.audience, units=units), failures


def canonical_units(claims, run_id, *, include_abstentions=False):
    return [compile_draft(ExplanationDraft(unit_id=f'deterministic:{c.claim_id}', claim_id=c.claim_id,
                         parts=[ExplanationPart(kind='canonical')]), c, run_id)
            for c in claims if (include_abstentions or c.status == ClaimStatus.VERIFIED) and c.claim_type != 'question_answer']
