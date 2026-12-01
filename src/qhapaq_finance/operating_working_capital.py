"""Versioned, paired operating working capital certification."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from enum import Enum
from pathlib import Path

from .accounting import (
    AccountingEvidenceFailure,
    AccountingEvidenceFailureKind,
    AccountingEvidenceGap,
    AccountingEvidenceGapKind,
)
from .evidence import EvidenceKind, FilingRef, FinancialFact, PeriodKind
from .financial_canonicalization import (
    UNRESOLVED_CURRENT_BORROWINGS,
    RawFact,
    SemanticEvidence,
    compatible_reported_amount,
)
from .financial_canonicalization import PeriodKind as RawPeriodKind

OWC_V1 = "operating_working_capital/v1"
OWC_METRICS = (
    "operating_current_assets_opening",
    "operating_current_liabilities_opening",
    "operating_current_assets_closing",
    "operating_current_liabilities_closing",
)

_FINANCIAL = frozenset(
    {
        "CashAndCashEquivalentsAtCarryingValue",
        "MarketableSecuritiesCurrent",
        "ShortTermInvestments",
        "AvailableForSaleSecuritiesDebtSecurities",
        "LongTermDebt",
        "LongTermDebtCurrent",
        "CommercialPaper",
        *UNRESOLVED_CURRENT_BORROWINGS,
    }
)
_ASSET_FINANCIAL = frozenset(
    {
        "CashAndCashEquivalentsAtCarryingValue",
        "MarketableSecuritiesCurrent",
        "ShortTermInvestments",
        "AvailableForSaleSecuritiesDebtSecurities",
    }
)
# These categories need a jointly validated policy outside OWC before they may
# enter a sum or an exclusion. V1 does not recast leases or net collateral.
_PAIRED_TREATMENT = frozenset(
    {
        "RestrictedCashAndCashEquivalentsAtCarryingValue",
        "RestrictedInvestments",
        "InsuranceReserveCurrent",
        "OperatingLeaseLiabilityCurrent",
        "FinanceLeaseLiabilityCurrent",
        "CapitalLeaseObligationsCurrent",
    }
)
_RESTRICTED_ASSETS = frozenset(
    {"RestrictedCashAndCashEquivalentsAtCarryingValue", "RestrictedInvestments"}
)
_MIXED = frozenset(
    {
        "OtherAssetsCurrent",
        "OtherLiabilitiesCurrent",
        "PrepaidExpenseAndOtherAssetsCurrent",
        "AccruedLiabilitiesAndOtherLiabilitiesCurrent",
    }
)


_ASSET_OPERATING = {
    "AccountsReceivableNetCurrent": "receivables",
    "ReceivablesNetCurrent": "receivables",
    "InventoryNet": "inventory",
    "PrepaidExpenseCurrent": "prepaid",
}
_LIABILITY_OPERATING = {
    "AccountsPayableCurrent": "payables",
    "EmployeeRelatedLiabilitiesCurrent": "employee_accruals",
    "AccruedLiabilitiesCurrent": "accruals",
}


class OWCEconomicClass(str, Enum):
    OPERATING = "OPERATING"
    FINANCING = "FINANCING"
    NON_OPERATING = "NON_OPERATING"
    MIXED = "MIXED"
    UNRESOLVED = "UNRESOLVED"


class OWCEvidenceState(str, Enum):
    REPORTED = "REPORTED"
    INCLUDED = "INCLUDED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    MISSING = "MISSING"
    CONTRADICTORY = "CONTRADICTORY"


@dataclass(frozen=True)
class OWCLine:
    fact_id: str
    accession: str
    source_identity: str
    coverage: tuple[str, ...]

    @classmethod
    def from_fact(cls, fact: RawFact, *coverage: str) -> OWCLine:
        return cls(fact.fact_id, fact.accession, fact.source_identity, coverage)

    @property
    def source_key(self) -> tuple[str, str, str]:
        return self.accession, self.source_identity, self.fact_id


@dataclass(frozen=True)
class OWCComponent:
    """Reviewed classification of one non-overlapping economic component."""

    key: str
    economic_class: OWCEconomicClass
    state: OWCEvidenceState
    basis: str = ""
    witness: OWCLine | None = None


@dataclass(frozen=True)
class OWCRepresentation:
    """Direct lines (including a single subtotal), or total minus exclusions."""

    lines: tuple[OWCLine, ...]
    total: OWCLine | None = None


@dataclass(frozen=True)
class OWCEndpoint:
    end: date
    accession: str
    asset_components: tuple[OWCComponent, ...]
    liability_components: tuple[OWCComponent, ...]
    asset_representations: tuple[OWCRepresentation, ...]
    liability_representations: tuple[OWCRepresentation, ...]


@dataclass(frozen=True)
class OWCPolicy:
    """Explicit reviewed policy input. Raw facts alone cannot opt into certification."""

    version: str
    cutoff: date
    opening: OWCEndpoint
    closing: OWCEndpoint


@dataclass(frozen=True)
class OWCCertification:
    policy: OWCPolicy
    opening_assets: FinancialFact
    opening_liabilities: FinancialFact
    closing_assets: FinancialFact
    closing_liabilities: FinancialFact
    source_observations: tuple[OWCLine, ...] = ()
    relationship_checksums: tuple[str, ...] = ()

    @property
    def facts(self) -> tuple[FinancialFact, ...]:
        return (
            self.opening_assets,
            self.opening_liabilities,
            self.closing_assets,
            self.closing_liabilities,
        )

    @property
    def change(self) -> float:
        return (self.closing_assets.value - self.closing_liabilities.value) - (
            self.opening_assets.value - self.opening_liabilities.value
        )


def _perimeter(components: tuple[OWCComponent, ...]) -> frozenset[tuple[str, OWCEconomicClass]]:
    return frozenset((item.key, item.economic_class) for item in components)


def certify_operating_working_capital(
    facts: tuple[RawFact, ...],
    policy: OWCPolicy,
    *,
    opening_end: date,
    closing_end: date,
    unit: str,
    semantic_extensions: Mapping[tuple[str, str], SemanticEvidence] | None = None,
) -> OWCCertification:
    """Resolve the same economic perimeter at both exact accounting endpoints."""
    if policy.version != OWC_V1 or not opening_end < closing_end <= policy.cutoff:
        raise AccountingEvidenceFailure(
            AccountingEvidenceFailureKind.CANONICAL_INVARIANT,
            OWC_METRICS[0],
            target_end=opening_end,
            detail="unsupported OWC version or accounting window",
        )
    index: dict[tuple[str, str, str], set[RawFact]] = {}
    for fact in facts:
        index.setdefault((fact.accession, fact.source_identity, fact.fact_id), set()).add(fact)

    selected: list[FinancialFact] = []
    source_observations: set[OWCLine] = set()
    relationship_checksums: set[str] = set()
    for endpoint, end, metrics in (
        (policy.opening, opening_end, OWC_METRICS[:2]),
        (policy.closing, closing_end, OWC_METRICS[2:]),
    ):
        if endpoint.end != end:
            raise AccountingEvidenceGap(
                AccountingEvidenceGapKind.PERIOD_COVERAGE_GAP,
                metrics[0],
                target_end=end,
                detail="policy endpoint differs from TTM accounting window",
            )
        asset, asset_keys, asset_sources, asset_checksums = _certify_balance(
            index,
            policy.cutoff,
            endpoint,
            metrics[0],
            unit,
            endpoint.asset_components,
            endpoint.asset_representations,
            "AssetsCurrent",
            semantic_extensions or {},
        )
        liabilities, liability_keys, liability_sources, liability_checksums = _certify_balance(
            index,
            policy.cutoff,
            endpoint,
            metrics[1],
            unit,
            endpoint.liability_components,
            endpoint.liability_representations,
            "LiabilitiesCurrent",
            semantic_extensions or {},
        )
        if asset_keys & liability_keys:
            raise AccountingEvidenceFailure(
                AccountingEvidenceFailureKind.CANONICAL_INVARIANT,
                metrics[1],
                target_end=end,
                detail="asset and liability monetary coverage overlaps",
            )
        if _filing_context(asset) != _filing_context(liabilities):
            raise AccountingEvidenceFailure(
                AccountingEvidenceFailureKind.AMBIGUOUS_CONTEXT,
                metrics[1],
                target_end=end,
                detail="asset and liability facts do not share filing context",
            )
        selected.extend((asset, liabilities))
        source_observations.update((*asset_sources, *liability_sources))
        relationship_checksums.update((*asset_checksums, *liability_checksums))

    for index_side, (opening, closing) in enumerate(
        (
            (policy.opening.asset_components, policy.closing.asset_components),
            (policy.opening.liability_components, policy.closing.liability_components),
        )
    ):
        if _perimeter(opening) != _perimeter(closing):
            raise AccountingEvidenceGap(
                AccountingEvidenceGapKind.REQUIRED_COMPONENT_MISSING,
                OWC_METRICS[2 + index_side],
                target_end=closing_end,
                detail="opening and closing economic perimeters differ",
            )
    opening_assets, opening_liabilities, closing_assets, closing_liabilities = selected
    return OWCCertification(
        policy,
        opening_assets,
        opening_liabilities,
        closing_assets,
        closing_liabilities,
        tuple(sorted(source_observations, key=lambda line: line.source_key)),
        tuple(sorted(relationship_checksums)),
    )


def _filing_context(fact: FinancialFact) -> tuple[str, int, str, date]:
    return fact.filing.filing_type, fact.fiscal_year, fact.fiscal_period, fact.filing.filing_date


def _certify_balance(
    index: dict[tuple[str, str, str], set[RawFact]],
    cutoff: date,
    endpoint: OWCEndpoint,
    metric: str,
    unit: str,
    components: tuple[OWCComponent, ...],
    representations: tuple[OWCRepresentation, ...],
    total_concept: str,
    semantic_extensions: Mapping[tuple[str, str], SemanticEvidence],
) -> tuple[FinancialFact, set[tuple[str, str]], tuple[OWCLine, ...], set[str]]:
    filing_context: tuple[str, int, str, date] | None = None
    assets = total_concept == "AssetsCurrent"
    standard_operating = _ASSET_OPERATING if assets else _LIABILITY_OPERATING
    financial = _ASSET_FINANCIAL if assets else _FINANCIAL - _ASSET_FINANCIAL - {"LongTermDebt"}
    observations_by_concept: dict[tuple[str, str], list[RawFact]] = {}
    for group in index.values():
        for fact in group:
            if (
                fact.accession == endpoint.accession
                and fact.source_identity
                and fact.filing_form in {"10-K", "10-Q"}
                and endpoint.end <= fact.filing_date <= cutoff
                and fact.end == endpoint.end
                and fact.period_kind is RawPeriodKind.INSTANT
                and fact.unit == unit
                and not fact.dimensions
                and fact.consolidated
            ):
                observations_by_concept.setdefault((fact.taxonomy, fact.concept), []).append(fact)

    def gap(detail: str) -> AccountingEvidenceGap:
        return AccountingEvidenceGap(
            AccountingEvidenceGapKind.REQUIRED_COMPONENT_MISSING,
            metric,
            target_end=endpoint.end,
            detail=detail,
        )

    def conflict(detail: str) -> AccountingEvidenceFailure:
        return AccountingEvidenceFailure(
            AccountingEvidenceFailureKind.AMBIGUOUS_CONTEXT,
            metric,
            target_end=endpoint.end,
            detail=detail,
        )

    def context_of(fact: RawFact) -> tuple[str, int, str, date]:
        return fact.filing_form, fact.fiscal_year, fact.fiscal_period, fact.filing_date

    def reconcile(candidates: list[RawFact], preferred: RawFact | None = None) -> RawFact:
        reported = [(fact, _reported_amount(fact)[0]) for fact in candidates]
        amounts = {amount for _, amount in reported}
        best = (
            next(iter(amounts))
            if len(amounts) == 1
            else compatible_reported_amount(
                tuple((amount, fact.xbrl_decimals) for fact, amount in reported)
            )
        )
        if best is None:
            raise conflict(f"contradictory observations for {candidates[0].concept}")
        return min(
            (fact for fact, amount in reported if amount == best),
            key=lambda fact: (
                _reported_amount(fact)[1],
                fact != preferred,
                fact.source_identity,
                fact.fact_id,
            ),
        )

    def resolve(line: OWCLine) -> RawFact:
        nonlocal filing_context
        matches = index.get(line.source_key, set())
        if len(matches) != 1:
            if matches:
                raise conflict(f"contradictory filing fact {line.fact_id}")
            raise gap(f"missing filing fact {line.fact_id}")
        fact = next(iter(matches))
        candidates = observations_by_concept.get((fact.taxonomy, fact.concept), [])
        if fact not in candidates:
            raise gap(f"ineligible context, unit, date or cutoff for {line.fact_id}")
        context = context_of(fact)
        if filing_context is not None and filing_context != context:
            raise conflict("balance facts do not share filing context")
        filing_context = context
        return reconcile([item for item in candidates if context_of(item) == context], fact)

    def remember(fact: RawFact) -> None:
        lineage[(fact.accession, fact.source_identity, fact.fact_id)] = fact

    relationship_checksums: set[str] = set()

    def supports_subtotal(fact: RawFact, coverage: set[str]) -> bool:
        evidence = semantic_extensions.get((fact.taxonomy, fact.concept))
        qname = f"{fact.taxonomy}:{fact.concept}"
        parent = f"us-gaap:{total_concept}"
        if (
            fact.taxonomy == "us-gaap"
            or evidence is None
            or evidence.concept.qname != qname
            or evidence.concept.period_type is not RawPeriodKind.INSTANT
            or evidence.target_metric != metric
            or not evidence.source_artifact_checksum
            or evidence.contradictory
        ):
            return False
        roles = {
            arc.role
            for arc in evidence.relationships.presentations
            if arc.parent == parent and arc.child == qname
        }
        matches = any(
            arc.parent == parent
            and arc.child == qname
            and arc.weight == 1
            and arc.period_compatible
            and arc.role in roles
            for arc in evidence.relationships.calculations
        )
        child_keys = []
        for arc in evidence.relationships.calculations:
            if arc.parent != qname:
                continue
            taxonomy, _, concept = arc.child.partition(":")
            if (
                taxonomy != "us-gaap"
                or concept not in standard_operating
                or arc.weight != 1
                or not arc.period_compatible
                or arc.role not in roles
                or not any(
                    link.parent == qname and link.child == arc.child and link.role == arc.role
                    for link in evidence.relationships.presentations
                )
            ):
                return False
            child_keys.append(standard_operating[concept])
        matches = matches and len(child_keys) == len(coverage) and set(child_keys) == coverage
        if matches:
            relationship_checksums.add(evidence.source_artifact_checksum)
        return matches

    def verify_operating_amount(fact: RawFact, coverage: set[str]) -> None:
        children: list[RawFact] = []
        for key in sorted(coverage):
            candidates = [
                candidate
                for concept, component in standard_operating.items()
                if component == key
                for candidate in observations_by_concept.get(("us-gaap", concept), [])
                if context_of(candidate) == filing_context
            ]
            if candidates:
                child = reconcile(candidates)
                if child.value < 0:
                    raise conflict(f"negative current operating observation {child.concept}")
                children.append(child)
                remember(child)
        child_amounts = [_reported_amount(child) for child in children]
        minimum = sum((value - radius for value, radius in child_amounts), Decimal(0))
        maximum = sum((value + radius for value, radius in child_amounts), Decimal(0))
        amount, radius = _reported_amount(fact)
        if minimum > amount + radius or (
            len(children) == len(coverage) and maximum < amount - radius
        ):
            raise conflict(f"{fact.concept} conflicts with disclosed current components")

    declared = {item.key: item for item in components}
    if len(declared) != len(components) or "" in declared:
        raise conflict("duplicate or empty economic coverage")
    if total_concept == "AssetsCurrent" and (
        "inventory" not in declared
        or declared["inventory"].economic_class is not OWCEconomicClass.OPERATING
    ):
        raise gap("inventory treatment must be explicitly covered")
    lineage: dict[tuple[str, str, str], RawFact] = {}
    active: set[str] = set()
    for component in components:
        if component.state is OWCEvidenceState.CONTRADICTORY:
            raise conflict(f"contradictory evidence for {component.key}")
        if component.state is OWCEvidenceState.MISSING or component.economic_class in {
            OWCEconomicClass.MIXED,
            OWCEconomicClass.UNRESOLVED,
        }:
            raise gap(f"unresolved economic coverage for {component.key}")
        if component.state is OWCEvidenceState.NOT_APPLICABLE:
            concepts = {
                concept for concept, key in standard_operating.items() if key == component.key
            }
            if any(
                candidate.value != 0
                for concept in concepts
                for candidate in observations_by_concept.get(("us-gaap", concept), [])
            ):
                raise conflict(
                    f"reported observations contradict inapplicability of {component.key}"
                )
            # RawFact is monetary evidence. A reported zero stays REPORTED;
            # the current inputs cannot authenticate a narrative of inapplicability.
            raise gap(f"no specific non-monetary evidence of inapplicability for {component.key}")
        active.add(component.key)
        if component.witness is not None:
            if not component.basis.strip() or component.key not in component.witness.coverage:
                raise gap(f"invalid coverage evidence for {component.key}")
            witness = resolve(component.witness)
            if component.economic_class is OWCEconomicClass.OPERATING and not (
                witness.taxonomy == "us-gaap"
                and standard_operating.get(witness.concept) == component.key
                or supports_subtotal(witness, set(component.witness.coverage))
            ):
                raise gap(f"witness does not establish operating coverage for {component.key}")
            remember(witness)

    if not representations:
        raise gap("no complete balance representation")

    operating = {
        key for key in active if declared[key].economic_class is OWCEconomicClass.OPERATING
    }
    if not operating:
        raise gap("no reported operating coverage")
    monetary: set[tuple[str, str]] = set()
    amounts: list[tuple[Decimal, Decimal]] = []
    direct_coverage: set[str] = set()
    has_residual = False
    for rep in representations:
        covered: set[str] = set()
        observations: set[tuple[str, str]] = set()
        exclusion_classes: set[str] = set()
        values: list[tuple[Decimal, Decimal]] = []
        for line in (*rep.lines, *((rep.total,) if rep.total else ())):
            fact = resolve(line)
            key = (fact.taxonomy, fact.concept)
            if key in observations:
                raise conflict(f"duplicate balance fact {fact.concept}")
            observations.add(key)
            monetary.add(key)
            remember(fact)
            values.append(_reported_amount(fact))
            coverage = set(line.coverage)
            if len(coverage) != len(line.coverage):
                raise conflict("duplicate coverage on one balance fact")
            if line is rep.total:
                if (fact.taxonomy, fact.concept) != (
                    "us-gaap",
                    total_concept,
                ) or coverage != active:
                    raise gap(
                        "residual requires a reported current total covering all active components"
                    )
                continue
            if not coverage or not coverage <= active or covered & coverage:
                raise conflict("unknown or overlapping economic coverage")
            covered.update(coverage)
            if fact.concept in _PAIRED_TREATMENT:
                raise gap(f"coherent lease or insurance treatment is unverified for {fact.concept}")
            if fact.concept in _MIXED or fact.concept in {"AssetsCurrent", "LiabilitiesCurrent"}:
                raise gap(
                    f"mixed balance cannot be used as a single classified line: {fact.concept}"
                )
            if rep.total is None:
                expected_key = (
                    standard_operating.get(fact.concept) if fact.taxonomy == "us-gaap" else None
                )
                if not (
                    expected_key is not None
                    and coverage == {expected_key}
                    or len(coverage) > 1
                    and supports_subtotal(fact, coverage)
                ):
                    raise gap(f"current operating classification is unverified for {fact.concept}")
                verify_operating_amount(fact, coverage)
            elif (
                fact.taxonomy != "us-gaap"
                or fact.concept not in financial
                or len(coverage) != 1
                or any(
                    declared[key_name].economic_class
                    is not (
                        OWCEconomicClass.NON_OPERATING if assets else OWCEconomicClass.FINANCING
                    )
                    for key_name in coverage
                )
            ):
                raise gap(f"current financial exclusion is unverified for {fact.concept}")
            if rep.total is not None:
                if fact.concept in UNRESOLVED_CURRENT_BORROWINGS:
                    raise gap(f"overlap of current borrowing is unverified for {fact.concept}")
                exclusion_class = (
                    "marketable_securities"
                    if fact.concept in _ASSET_FINANCIAL
                    and fact.concept != "CashAndCashEquivalentsAtCarryingValue"
                    else fact.concept
                )
                if exclusion_class in exclusion_classes:
                    raise conflict(f"overlapping financial exclusions for {exclusion_class}")
                exclusion_classes.add(exclusion_class)
            if values[-1][0] < 0:
                raise conflict(f"negative current component {fact.concept}")
            for key_name in coverage:
                component = declared[key_name]
                if component.state is OWCEvidenceState.INCLUDED and not component.basis.strip():
                    raise gap(f"no inclusion evidence for {key_name}")
                if len(coverage) > 1 and (
                    component.state is not OWCEvidenceState.INCLUDED or component.witness != line
                ):
                    raise gap(f"aggregate lacks evidenced coverage for {key_name}")
        expected = active - operating if rep.total else operating
        if covered != expected:
            scope = "residual exclusions" if rep.total else "direct coverage"
            raise gap(f"incomplete {scope}: {sorted(expected - covered)}")
        if rep.total:
            exclusions = {concept for _, concept in observations}
            has_residual = True
            outstanding = {
                fact.concept
                for group in observations_by_concept.values()
                for fact in group
                if fact.concept in financial | _PAIRED_TREATMENT | _MIXED
                and fact.concept not in exclusions
                and fact.value != 0
                and context_of(fact) == filing_context
            }
            if outstanding:
                raise gap(
                    "residual includes unexcluded financial or restricted facts: "
                    f"{sorted(outstanding)}"
                )
            total, _ = values[-1]
            amount = total - sum((value for value, _ in values[:-1]), Decimal(0))
        else:
            direct_coverage.update(covered)
            amount = sum((value for value, _ in values), Decimal(0))
        if amount < 0:
            raise conflict(
                "negative operating balance implies overlapping or inconsistent coverage"
            )
        radius = sum((radius for _, radius in values), Decimal(0))
        amounts.append((amount, radius))

    if not has_residual:
        if active - operating or any(
            fact.value != 0 and context_of(fact) == filing_context
            for group in observations_by_concept.values()
            for fact in group
            if fact.concept in financial | _PAIRED_TREATMENT | _MIXED
        ):
            raise gap(
                "direct coverage requires reconciliation to the current total and its exclusions"
            )
        totals = [
            fact
            for fact in observations_by_concept.get(("us-gaap", total_concept), [])
            if context_of(fact) == filing_context
        ]
        if not totals:
            raise gap("direct coverage lacks a reported current total")
        current_total = reconcile(totals)
        remember(current_total)
        amounts.append(_reported_amount(current_total))

    for (taxonomy, concept), candidates in observations_by_concept.items():
        component_key = standard_operating.get(concept) if taxonomy == "us-gaap" else None
        relevant = [fact for fact in candidates if context_of(fact) == filing_context]
        if (
            component_key is not None
            and relevant
            and reconcile(relevant).value != 0
            and component_key not in operating
        ):
            raise gap(f"uncovered current operating observation {concept}")

    unsupported = {key for key in operating - direct_coverage if declared[key].witness is None}
    if unsupported:
        raise gap(f"residual leaves operating classifications unproved: {sorted(unsupported)}")
    if not direct_coverage:
        witnessed: set[str] = set()
        observations_seen: set[tuple[str, str]] = set()
        witness_amounts: list[tuple[Decimal, Decimal]] = []
        for line in sorted(
            {declared[key].witness for key in operating} - {None},
            key=lambda line: line.source_key if line else (),
        ):
            assert line is not None
            coverage = set(line.coverage)
            fact = resolve(line)
            semantic_key = (fact.taxonomy, fact.concept)
            if (
                len(coverage) != len(line.coverage)
                or not coverage <= operating
                or witnessed & coverage
                or semantic_key in observations_seen
                or any(declared[key].witness != line for key in coverage)
                or not (
                    fact.taxonomy == "us-gaap"
                    and coverage == {standard_operating.get(fact.concept)}
                    or len(coverage) > 1
                    and supports_subtotal(fact, coverage)
                )
            ):
                raise conflict("overlapping or unsupported residual operating witnesses")
            verify_operating_amount(fact, coverage)
            witnessed.update(coverage)
            observations_seen.add(semantic_key)
            witness_amounts.append(_reported_amount(fact))
        amounts.append(
            (
                sum((value for value, _ in witness_amounts), Decimal(0)),
                sum((radius for _, radius in witness_amounts), Decimal(0)),
            )
        )
    lower = max(value - radius for value, radius in amounts)
    upper = min(value + radius for value, radius in amounts)
    if lower > upper:
        raise conflict("complete OWC representations do not reconcile at source precision")
    consistent = [(value, radius) for value, radius in amounts if lower <= value <= upper]
    if not consistent:
        raise gap("no observed balance lies within the common source precision")
    amount = min(consistent, key=lambda item: (item[1], item[0]))[0]
    lineage_facts = sorted(lineage.values(), key=lambda fact: (fact.source_identity, fact.fact_id))
    anchor = lineage_facts[0]
    return (
        FinancialFact(
            f"{OWC_V1}:{metric}:{endpoint.end}",
            metric,
            float(amount),
            unit,
            EvidenceKind.FACT,
            PeriodKind.INSTANT,
            None,
            endpoint.end,
            anchor.fiscal_year,
            anchor.fiscal_period,
            FilingRef(
                anchor.accession,
                anchor.filing_form,
                anchor.filing_date,
                Path("."),
                anchor.source_identity,
            ),
            ",".join(f.fact_id for f in lineage_facts),
            OWC_V1,
            tuple(f.fact_id for f in lineage_facts),
            tuple(f.accession for f in lineage_facts),
        ),
        monetary,
        tuple(OWCLine.from_fact(fact) for fact in lineage_facts),
        relationship_checksums,
    )


def _reported_amount(fact: RawFact) -> tuple[Decimal, Decimal]:
    amount = fact.xbrl_value if fact.xbrl_value is not None else Decimal(str(fact.value))
    decimals = fact.xbrl_decimals
    radius = Decimal(5).scaleb(-decimals - 1) if isinstance(decimals, int) else Decimal(0)
    return amount, radius
