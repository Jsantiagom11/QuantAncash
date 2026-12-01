from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from qhapaq_finance.accounting import AccountingEvidenceFailure, AccountingEvidenceGap
from qhapaq_finance.financial_canonicalization import (
    PeriodKind,
    RawFact,
    SemanticEvidence,
    XbrlCalculationArc,
    XbrlConcept,
    XbrlPresentationArc,
    XbrlRelationshipSet,
)
from qhapaq_finance.operating_working_capital import (
    OWCComponent,
    OWCEconomicClass,
    OWCEndpoint,
    OWCEvidenceState,
    OWCLine,
    OWCPolicy,
    OWCRepresentation,
    certify_operating_working_capital,
)
from tests.aapl_debt_precision import aapl_debt_observations

OPEN = date(2025, 9, 30)
CLOSE = date(2026, 9, 30)
CUTOFF = date(2026, 11, 27)


def _endpoint(end, offset=0):
    accession = f"0000000000-{end.year % 100:02}-000001"

    def fact(concept, value):
        return RawFact(
            concept,
            "us-gaap",
            concept,
            value,
            "USD",
            PeriodKind.INSTANT,
            None,
            end,
            end.year,
            "Q3",
            "10-Q",
            accession,
            date(end.year, 11, 4),
            "verified-artifact",
            xbrl_value=Decimal(value),
            xbrl_decimals="INF",
        )

    ar = fact("AccountsReceivableNetCurrent", 75 + offset)
    inventory = fact("InventoryNet", 25)
    cash = fact("CashAndCashEquivalentsAtCarryingValue", 40)
    total = fact("AssetsCurrent", 140 + offset)
    payable = fact("AccountsPayableCurrent", 35)
    debt = fact("LongTermDebtCurrent", 15)
    total_liabilities = fact("LiabilitiesCurrent", 50)
    assets = (
        OWCComponent("receivables", OWCEconomicClass.OPERATING, OWCEvidenceState.REPORTED),
        OWCComponent("inventory", OWCEconomicClass.OPERATING, OWCEvidenceState.REPORTED),
        OWCComponent("cash", OWCEconomicClass.NON_OPERATING, OWCEvidenceState.REPORTED),
    )
    liabilities = (
        OWCComponent("payables", OWCEconomicClass.OPERATING, OWCEvidenceState.REPORTED),
        OWCComponent("debt", OWCEconomicClass.FINANCING, OWCEvidenceState.REPORTED),
    )
    return (
        OWCEndpoint(
            end,
            accession,
            assets,
            liabilities,
            (
                OWCRepresentation(
                    (
                        OWCLine.from_fact(ar, "receivables"),
                        OWCLine.from_fact(inventory, "inventory"),
                    )
                ),
                OWCRepresentation(
                    (OWCLine.from_fact(cash, "cash"),),
                    OWCLine.from_fact(total, "receivables", "inventory", "cash"),
                ),
            ),
            (
                OWCRepresentation((OWCLine.from_fact(payable, "payables"),)),
                OWCRepresentation(
                    (OWCLine.from_fact(debt, "debt"),),
                    OWCLine.from_fact(total_liabilities, "payables", "debt"),
                ),
            ),
        ),
        (ar, inventory, cash, total, payable, debt, total_liabilities),
    )


def _debt_free_endpoint(end, offset=0):
    endpoint, facts = _endpoint(end, offset)
    total = replace(facts[-1], value=35, xbrl_value=Decimal(35))
    return replace(
        endpoint,
        liability_components=endpoint.liability_components[:1],
        liability_representations=(
            endpoint.liability_representations[0],
            OWCRepresentation((), OWCLine.from_fact(total, "payables")),
        ),
    ), (*facts[:-2], total)


def _certify(first, second, facts, *, semantics=None):
    return certify_operating_working_capital(
        facts,
        OWCPolicy("operating_working_capital/v1", CUTOFF, first, second),
        opening_end=OPEN,
        closing_end=CLOSE,
        unit="USD",
        semantic_extensions=semantics,
    )


def test_complete_direct_and_residual_owc_certify_exact_change():
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE, 12)
    result = _certify(opening, closing, before + after)
    assert result.change == 12
    assert result.opening_assets.value == 100
    assert result.closing_assets.value == 112
    assert result.closing_liabilities.value == 35
    assert set(result.closing_assets.source_fact_ids) == {f.fact_id for f in after[:4]}
    assert set(result.closing_assets.source_accessions) == {closing.accession}


@pytest.mark.parametrize(
    "case",
    (
        "inventory",
        "embedded_cash",
        "duplicate",
        "incomplete_residual",
        "different_perimeter",
        "insurance",
        "lease",
        "wrong_date",
        "wrong_unit",
        "dimension",
        "future",
        "conflict",
    ),
)
def test_owc_fails_closed_with_contextual_diagnostics(case):
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE, 12)
    direct, residual = closing.asset_representations
    ar, inventory, cash, total, payable, debt, total_liabilities = after
    if case == "inventory":
        after = tuple(f for f in after if f != inventory)
    elif case == "embedded_cash":
        direct = replace(direct, lines=(OWCLine.from_fact(cash, "receivables", "inventory"),))
    elif case == "duplicate":
        direct = replace(direct, lines=(*direct.lines, direct.lines[0]))
    elif case == "incomplete_residual":
        residual = replace(residual, lines=())
    elif case == "different_perimeter":
        closing = replace(
            closing,
            asset_components=(
                *closing.asset_components,
                OWCComponent(
                    "prepaid",
                    OWCEconomicClass.OPERATING,
                    OWCEvidenceState.NOT_APPLICABLE,
                    "Disclosed as not applicable",
                    OWCLine.from_fact(total),
                ),
            ),
        )
    elif case == "insurance":
        line = replace(payable, concept="InsuranceReserveCurrent", taxonomy="uber")
        after = (*after, line)
        closing = replace(
            closing,
            liability_representations=(OWCRepresentation((OWCLine.from_fact(line, "payables"),)),),
        )
    elif case == "lease":
        line = replace(payable, concept="OperatingLeaseLiabilityCurrent")
        after = (*after, line)
        closing = replace(
            closing,
            liability_representations=(OWCRepresentation((OWCLine.from_fact(line, "payables"),)),),
        )
    elif case == "wrong_date":
        after = (replace(ar, end=OPEN), *after[1:])
    elif case == "wrong_unit":
        after = (replace(ar, unit="EUR"), *after[1:])
    elif case == "dimension":
        after = (replace(ar, dimensions=("member",)), *after[1:])
    elif case == "future":
        after = (replace(ar, filing_date=date(2026, 12, 1)), *after[1:])
    elif case == "conflict":
        after = (*after[:3], replace(total, value=170, xbrl_value=Decimal(170)), *after[4:])
    closing = replace(closing, asset_representations=(direct, residual))
    with pytest.raises((AccountingEvidenceGap, AccountingEvidenceFailure)) as error:
        _certify(opening, closing, before + after)
    assert error.value.target_end == CLOSE
    assert error.value.metric_id.startswith("operating_current_")
    assert error.value.detail


def test_owc_uses_source_precision_and_certifies_a_documented_subtotal():
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE, 12)
    ar, inventory, cash, total, *liabilities = after
    subtotal = replace(
        ar,
        fact_id="disclosed-subtotal",
        taxonomy="issuer",
        concept="OperatingCurrentAssetsSubtotal",
        value=112,
        xbrl_value=Decimal(112),
    )
    line = OWCLine.from_fact(subtotal, "receivables", "inventory")
    components = tuple(
        replace(
            item,
            state=OWCEvidenceState.INCLUDED,
            basis="Audited detail of the subtotal",
            witness=line,
        )
        if item.key != "cash"
        else item
        for item in closing.asset_components
    )
    closing = replace(
        closing,
        asset_components=components,
        asset_representations=(OWCRepresentation((line,)), closing.asset_representations[1]),
    )
    noisy_total = replace(total, value=153, xbrl_value=Decimal(153), xbrl_decimals=-1)
    qname = "issuer:OperatingCurrentAssetsSubtotal"
    parent = "us-gaap:AssetsCurrent"
    evidence = SemanticEvidence(
        XbrlConcept(qname, "urn:issuer", None, PeriodKind.INSTANT, None, None),
        (),
        XbrlRelationshipSet(
            (
                XbrlPresentationArc(parent, qname, "balance", 1.0, None),
                XbrlPresentationArc(
                    qname, "us-gaap:AccountsReceivableNetCurrent", "balance", 1.0, None
                ),
                XbrlPresentationArc(qname, "us-gaap:InventoryNet", "balance", 2.0, None),
            ),
            (
                XbrlCalculationArc(parent, qname, 1.0, "balance", True),
                XbrlCalculationArc(
                    qname, "us-gaap:AccountsReceivableNetCurrent", 1.0, "balance", True
                ),
                XbrlCalculationArc(qname, "us-gaap:InventoryNet", 1.0, "balance", True),
            ),
        ),
        "operating_current_assets_closing",
        "verified-artifact",
    )
    result = _certify(
        opening,
        closing,
        before + (subtotal, cash, noisy_total, *liabilities),
        semantics={(subtotal.taxonomy, subtotal.concept): evidence},
    )
    assert result.change == 12


def test_owc_gate_certifies_both_endpoints_and_preserves_legacy_status():
    import json
    from pathlib import Path

    from qhapaq_finance.financial_canonicalization import extract_company_facts
    from qhapaq_finance.sec_canonical_gate import SecCanonicalGateState, evaluate_sec_canonical_gate

    path = Path(__file__).parent / "fixtures/sec_corpus/AAPL/companyfacts.json"
    existing = (
        extract_company_facts(json.loads(path.read_bytes()), source_identity="fixture")
        + aapl_debt_observations()
    )
    opening, before = _debt_free_endpoint(date(2025, 6, 28))
    closing, after = _debt_free_endpoint(date(2026, 6, 27), 12)
    policy = OWCPolicy("operating_working_capital/v1", CUTOFF, opening, closing)
    legacy = evaluate_sec_canonical_gate(existing)
    assert legacy.state is SecCanonicalGateState.READY
    assert legacy.snapshot.working_capital_version == "legacy"

    result = evaluate_sec_canonical_gate(existing + before + after, working_capital_policy=policy)
    assert result.state is SecCanonicalGateState.READY
    assert result.snapshot.working_capital_version == policy.version
    assert result.snapshot.change_in_working_capital == 12
    assert result.snapshot.working_capital_certification.policy == policy

    gap = evaluate_sec_canonical_gate(existing, working_capital_policy=policy)
    assert gap.state is SecCanonicalGateState.GAP
    assert gap.snapshot is None
    assert gap.diagnostic.metric_id == "operating_current_assets_opening"
    assert gap.diagnostic.target_end == opening.end


def test_gate_rebinds_a_rounded_fact_to_the_compatible_precise_observation():
    import json
    from pathlib import Path

    from qhapaq_finance.financial_canonicalization import extract_company_facts
    from qhapaq_finance.sec_canonical_gate import SecCanonicalGateState, evaluate_sec_canonical_gate

    path = Path(__file__).parent / "fixtures/sec_corpus/AAPL/companyfacts.json"
    existing = (
        extract_company_facts(json.loads(path.read_bytes()), source_identity="fixture")
        + aapl_debt_observations()
    )
    opening, before = _debt_free_endpoint(date(2025, 6, 28))
    closing, after = _debt_free_endpoint(date(2026, 6, 27), 12)
    rounded = replace(
        after[1],
        fact_id="rounded-inventory",
        source_identity="rounded-native",
        value=30,
        xbrl_value=Decimal(30),
        xbrl_decimals=-1,
    )
    direct, residual = closing.asset_representations
    closing = replace(
        closing,
        asset_representations=(
            replace(direct, lines=(direct.lines[0], OWCLine.from_fact(rounded, "inventory"))),
            residual,
        ),
    )
    policy = OWCPolicy("operating_working_capital/v1", CUTOFF, opening, closing)
    result = evaluate_sec_canonical_gate(
        existing + before + after + (rounded,), working_capital_policy=policy
    )
    assert result.state is SecCanonicalGateState.READY, result
    certificate = result.snapshot.working_capital_certification
    assert certificate.change == 12
    assert OWCLine.from_fact(after[1]) in certificate.source_observations
    assert OWCLine.from_fact(rounded) not in certificate.source_observations


def test_reported_zero_inventory_remains_reported_and_reconciles():
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE)
    ar, inventory, cash, total, *liabilities = after
    inventory = replace(inventory, value=0, xbrl_value=Decimal(0))
    total = replace(total, value=115, xbrl_value=Decimal(115))
    result = _certify(opening, closing, before + (ar, inventory, cash, total, *liabilities))
    assert result.change == -25
    assert result.policy.closing.asset_components[1].state is OWCEvidenceState.REPORTED


def test_owc_residual_cannot_exclude_a_covered_operating_component():
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE, 12)
    direct, residual = closing.asset_representations
    residual = replace(residual, lines=(*residual.lines, direct.lines[0]))
    closing = replace(closing, asset_representations=(residual,))
    with pytest.raises(AccountingEvidenceGap, match="REQUIRED_COMPONENT_MISSING"):
        _certify(opening, closing, before + after)


def test_inventory_not_applicable_requires_specific_nonmonetary_evidence():
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE)
    declared = replace(
        closing.asset_components[1],
        state=OWCEvidenceState.NOT_APPLICABLE,
        basis="Reviewed note documents no inventory activity",
        witness=OWCLine.from_fact(after[3]),
    )
    closing = replace(
        closing,
        asset_components=(closing.asset_components[0], declared, closing.asset_components[2]),
    )
    with pytest.raises(AccountingEvidenceGap, match="REQUIRED_COMPONENT_MISSING") as error:
        _certify(opening, closing, before + after[:1] + after[2:])
    assert "no specific non-monetary evidence" in error.value.detail


def test_owc_assets_and_liabilities_share_the_same_filing_context():
    opening, before = _endpoint(OPEN)
    closing, after = _endpoint(CLOSE)
    altered = (*after[:4], *(replace(fact, fiscal_period="Q2") for fact in after[4:]))
    with pytest.raises(AccountingEvidenceFailure) as error:
        _certify(opening, closing, before + altered)
    assert error.value.detail == "asset and liability facts do not share filing context"


@pytest.mark.parametrize(
    "case", ("inapplicable", "noncurrent", "omitted_accrual", "subtotal_conflict")
)
def test_owc_review_regressions_do_not_publish_a_snapshot(case):
    import json
    from pathlib import Path

    from qhapaq_finance.financial_canonicalization import extract_company_facts
    from qhapaq_finance.sec_canonical_gate import SecCanonicalGateState, evaluate_sec_canonical_gate

    path = Path(__file__).parent / "fixtures/sec_corpus/AAPL/companyfacts.json"
    existing = (
        extract_company_facts(json.loads(path.read_bytes()), source_identity="fixture")
        + aapl_debt_observations()
    )
    endpoints = []
    all_facts = []
    for end, offset in ((date(2025, 6, 28), 0), (date(2026, 6, 27), 12)):
        endpoint, facts = _debt_free_endpoint(end, offset)
        ar, inventory, cash, total, ap, liabilities = facts
        direct, residual = endpoint.asset_representations
        if case == "inapplicable":
            declaration = replace(
                endpoint.asset_components[1],
                state=OWCEvidenceState.NOT_APPLICABLE,
                basis="Purported absence of inventory",
                witness=OWCLine.from_fact(total),
            )
            endpoint = replace(
                endpoint,
                asset_components=(
                    endpoint.asset_components[0],
                    declaration,
                    endpoint.asset_components[2],
                ),
                asset_representations=(replace(direct, lines=(direct.lines[0],)),),
            )
        elif case == "noncurrent":
            ppe = replace(ar, fact_id="ppe", concept="PropertyPlantAndEquipmentNet")
            facts = (*facts, ppe)
            endpoint = replace(
                endpoint,
                asset_representations=(
                    replace(direct, lines=(OWCLine.from_fact(ppe, "receivables"), direct.lines[1])),
                    residual,
                ),
            )
        elif case == "omitted_accrual":
            accrued = replace(
                ap,
                fact_id="accrued",
                concept="EmployeeRelatedLiabilitiesCurrent",
                value=10 + offset,
                xbrl_value=Decimal(10 + offset),
            )
            liabilities = replace(liabilities, value=45 + offset, xbrl_value=Decimal(45 + offset))
            facts = (*facts[:-1], liabilities, accrued)
            endpoint = replace(
                endpoint, liability_representations=endpoint.liability_representations[:1]
            )
        else:
            subtotal = replace(
                ar,
                fact_id="subtotal",
                taxonomy="issuer",
                concept="OperatingCurrentAssetsSubtotal",
                value=100 + offset,
                xbrl_value=Decimal(100 + offset),
            )
            line = OWCLine.from_fact(subtotal, "receivables", "inventory")
            components = tuple(
                replace(
                    item, state=OWCEvidenceState.INCLUDED, basis="Reported subtotal", witness=line
                )
                if item.key != "cash"
                else item
                for item in endpoint.asset_components
            )
            endpoint = replace(
                endpoint,
                asset_components=components,
                asset_representations=(OWCRepresentation((line,)), residual),
            )
            conflicting = replace(
                subtotal, fact_id="different-id", value=170, xbrl_value=Decimal(170)
            )
            facts = (inventory, cash, total, ap, liabilities, subtotal, conflicting)
        endpoints.append(endpoint)
        all_facts.extend(facts)
    policy = OWCPolicy("operating_working_capital/v1", CUTOFF, *endpoints)
    result = evaluate_sec_canonical_gate((*existing, *all_facts), working_capital_policy=policy)
    assert result.state in {SecCanonicalGateState.GAP, SecCanonicalGateState.BLOCKED}
    assert result.snapshot is None
