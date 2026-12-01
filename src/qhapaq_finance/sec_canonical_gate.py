"""Typed SEC-only gate for the existing canonical accounting boundary."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from typing import TYPE_CHECKING

from .accounting import (
    AccountingError,
    AccountingEvidenceFailure,
    AccountingEvidenceFailureKind,
    AccountingEvidenceGap,
    AccountingEvidenceGapKind,
    AccountingSnapshot,
    normalize_accounting_snapshot,
    promote_sec_accounting_evidence,
)
from .financial_canonicalization import RawFact, SemanticEvidence, compatible_reported_amount
from .financial_promotion import MetricPromotionPolicy, accounting_evidence_policies

if TYPE_CHECKING:
    from .operating_working_capital import OWCPolicy


class SecCanonicalGateState(str, Enum):
    READY = "READY"
    GAP = "GAP"
    BLOCKED = "BLOCKED"


class SecCanonicalReason(str, Enum):
    MISSING_STANDARD_CONCEPT = "MISSING_STANDARD_CONCEPT"
    STANDARD_CONCEPT_COVERAGE_GAP = "STANDARD_CONCEPT_COVERAGE_GAP"
    REQUIRED_COMPONENT_MISSING = "REQUIRED_COMPONENT_MISSING"
    PERIOD_COVERAGE_GAP = "PERIOD_COVERAGE_GAP"
    AMBIGUOUS_CONTEXT = "AMBIGUOUS_CONTEXT"
    EXTENSION_DISCOVERY_REQUIRED = "EXTENSION_DISCOVERY_REQUIRED"
    FILING_CONTEXT_REQUIRED = "FILING_CONTEXT_REQUIRED"
    MALFORMED_EVIDENCE = "MALFORMED_EVIDENCE"
    CANONICAL_CONFLICT = "CANONICAL_CONFLICT"
    CANONICAL_INVARIANT = "CANONICAL_INVARIANT"


SecCanonicalGapReason = SecCanonicalReason


@dataclass(frozen=True)
class SecCanonicalDiagnostic:
    metric_id: str
    target_end: date | None
    detail: str | None
    required_accession: str | None = None


@dataclass(frozen=True)
class SecCanonicalGateResult:
    state: SecCanonicalGateState
    reason: SecCanonicalReason | None
    snapshot: AccountingSnapshot | None
    diagnostic: SecCanonicalDiagnostic | None = None


def evaluate_sec_canonical_gate(
    raw_facts: tuple[RawFact, ...],
    *,
    semantic_extensions: Mapping[tuple[str, str], SemanticEvidence] | None = None,
    working_capital_policy: OWCPolicy | None = None,
) -> SecCanonicalGateResult:
    """Evaluate SEC accounting evidence without valuation, market data, or HTTP."""

    if working_capital_policy is not None:
        raw_facts = tuple(
            fact for fact in raw_facts if fact.filing_date <= working_capital_policy.cutoff
        )
    reconciled_facts = reconcile_source_observations(
        raw_facts,
        semantic_extensions=semantic_extensions,
    )
    if reconciled_facts is None:
        return SecCanonicalGateResult(
            SecCanonicalGateState.BLOCKED,
            SecCanonicalReason.CANONICAL_CONFLICT,
            None,
        )
    try:
        promoted, spec = promote_sec_accounting_evidence(
            reconciled_facts,
            semantic_extensions=semantic_extensions,
            working_capital_policy=working_capital_policy,
            _working_capital_source_facts=raw_facts if working_capital_policy is not None else None,
        )
        snapshot = normalize_accounting_snapshot(promoted, spec=spec, tax_rate=None)
    except AccountingEvidenceGap as exc:
        reason = {
            AccountingEvidenceGapKind.MISSING_STANDARD_CONCEPT: (
                SecCanonicalReason.MISSING_STANDARD_CONCEPT
            ),
            AccountingEvidenceGapKind.STANDARD_CONCEPT_COVERAGE_GAP: (
                SecCanonicalReason.STANDARD_CONCEPT_COVERAGE_GAP
            ),
            AccountingEvidenceGapKind.REQUIRED_COMPONENT_MISSING: (
                SecCanonicalReason.REQUIRED_COMPONENT_MISSING
            ),
            AccountingEvidenceGapKind.PERIOD_COVERAGE_GAP: SecCanonicalReason.PERIOD_COVERAGE_GAP,
        }[exc.kind]
        return SecCanonicalGateResult(
            SecCanonicalGateState.GAP,
            reason,
            None,
            SecCanonicalDiagnostic(
                exc.metric_id, exc.target_end, exc.detail, exc.required_accession
            ),
        )
    except AccountingEvidenceFailure as exc:
        reason = {
            AccountingEvidenceFailureKind.AMBIGUOUS_CONTEXT: SecCanonicalReason.AMBIGUOUS_CONTEXT,
            AccountingEvidenceFailureKind.CANONICAL_INVARIANT: (
                SecCanonicalReason.CANONICAL_INVARIANT
            ),
        }[exc.kind]
        return SecCanonicalGateResult(
            SecCanonicalGateState.BLOCKED,
            reason,
            None,
            SecCanonicalDiagnostic(exc.metric_id, exc.target_end, exc.detail),
        )
    except (AccountingError, TypeError, ValueError):
        return SecCanonicalGateResult(
            SecCanonicalGateState.BLOCKED,
            SecCanonicalReason.CANONICAL_INVARIANT,
            None,
        )
    return SecCanonicalGateResult(SecCanonicalGateState.READY, None, snapshot)


def _accounting_policy_surface() -> tuple[
    frozenset[tuple[str, str, str]],
    frozenset[tuple[str, str]],
]:
    concepts: set[tuple[str, str, str]] = set()
    metrics: set[tuple[str, str]] = set()

    def visit(policy: MetricPromotionPolicy) -> None:
        metrics.add((policy.metric_id, policy.unit))
        concepts.update((policy.taxonomy, concept, policy.unit) for concept in policy.concepts)
        for nested in policy.dependencies + policy.alternatives:
            visit(nested)

    for policy in accounting_evidence_policies():
        visit(policy)

    return frozenset(concepts), frozenset(metrics)


def reconcile_source_observations(
    raw_facts: tuple[RawFact, ...],
    *,
    semantic_extensions: Mapping[tuple[str, str], SemanticEvidence] | None = None,
) -> tuple[RawFact, ...] | None:
    authorized_concepts, authorized_metrics = _accounting_policy_surface()
    groups: dict[tuple[object, ...], list[int]] = {}

    for index, fact in enumerate(raw_facts):
        authorized = (fact.taxonomy, fact.concept, fact.unit) in authorized_concepts

        if not authorized and semantic_extensions is not None:
            semantic = semantic_extensions.get((fact.taxonomy, fact.concept))
            authorized = (
                semantic is not None and (semantic.target_metric, fact.unit) in authorized_metrics
            )

        if not authorized:
            continue

        key = (
            fact.taxonomy,
            fact.concept,
            fact.unit,
            fact.period_kind,
            fact.start,
            fact.end,
            fact.fiscal_year,
            fact.fiscal_period,
            fact.filing_form,
            fact.accession,
            fact.filing_date,
            fact.dimensions,
            fact.consolidated,
        )
        groups.setdefault(key, []).append(index)

    discarded: set[int] = set()
    for indexes in groups.values():
        if len(indexes) == 1:
            continue
        observations = tuple(
            (
                fact.xbrl_value if fact.xbrl_value is not None else Decimal(str(fact.value)),
                fact.xbrl_decimals,
            )
            for fact in (raw_facts[index] for index in indexes)
        )
        if len({value for value, _ in observations}) == 1:
            continue
        best = compatible_reported_amount(observations)
        if best is None:
            return None
        discarded.update(
            index for index, (value, _) in zip(indexes, observations, strict=True) if value != best
        )
    if not discarded:
        return raw_facts
    return tuple(fact for index, fact in enumerate(raw_facts) if index not in discarded)
