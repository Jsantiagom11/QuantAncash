import json
from dataclasses import fields, replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from qhapaq_finance import financial_promotion
from qhapaq_finance.accounting import AccountingEvidenceSpec
from qhapaq_finance.evidence import EvidenceKind, FilingRef, FinancialFact
from qhapaq_finance.evidence import PeriodKind as EvidencePeriodKind
from qhapaq_finance.financial_canonicalization import PeriodKind, RawFact, extract_company_facts
from qhapaq_finance.financial_promotion import (
    FinancialPromotionError,
    FinancialPromotionFailureKind,
    MetricPromotionPolicy,
    MultiPeriodFinancialPromoter,
    PromotionStrategy,
    accounting_evidence_policies,
)
from tests.aapl_debt_precision import aapl_debt_observations


def _instant(**changes: object) -> RawFact:
    base = RawFact(
        "cash",
        "us-gaap",
        "CashAndCashEquivalentsAtCarryingValue",
        10,
        "USD",
        PeriodKind.INSTANT,
        None,
        date(2025, 12, 31),
        2025,
        "FY",
        "10-K",
        "0000000000-25-000001",
        date(2026, 1, 1),
        "sha",
    )
    from dataclasses import replace

    return replace(base, **changes)


def _fact(value: float, start: date, end: date, fp: str, *, unit: str = "USD") -> RawFact:
    return RawFact(
        "id" + fp + end.isoformat(),
        "us-gaap",
        "OperatingIncomeLoss",
        value,
        unit,
        PeriodKind.DURATION,
        start,
        end,
        2025,
        fp,
        "10-Q" if fp != "FY" else "10-K",
        "0000000000-25-000001",
        date(2026, 1, 1),
        "sha",
    )


def _canonical_instant(
    identifier: str, end: date, *, unit: str = "USD", method: str = "canonical SEC company facts"
) -> FinancialFact:
    return FinancialFact(
        identifier,
        "net_working_capital",
        10,
        unit,
        EvidenceKind.FACT,
        EvidencePeriodKind.INSTANT,
        None,
        end,
        2026,
        "Q3",
        FilingRef("0000000000-26-000001", "10-Q", date(2026, 7, 1), Path("."), "sha"),
        identifier,
        method,
        (identifier,),
        ("0000000000-26-000001",),
    )


def test_promoter_selects_only_comparable_fy_and_ytd_contexts() -> None:
    facts = (
        _fact(100, date(2022, 1, 1), date(2022, 12, 31), "FY"),
        _fact(70, date(2022, 1, 1), date(2022, 9, 30), "Q3"),
        _fact(90, date(2023, 1, 1), date(2023, 9, 30), "Q3"),
    )
    result = MultiPeriodFinancialPromoter().promote_ttm(facts, concept="OperatingIncomeLoss")
    assert result.value == 120


def test_promoter_rejects_incompatible_ytd_windows() -> None:
    facts = (
        _fact(100, date(2024, 1, 1), date(2024, 12, 31), "FY"),
        _fact(70, date(2024, 1, 1), date(2024, 6, 30), "Q2"),
        _fact(90, date(2025, 1, 1), date(2025, 9, 30), "Q3"),
    )
    with pytest.raises(FinancialPromotionError):
        MultiPeriodFinancialPromoter().promote_ttm(facts, concept="OperatingIncomeLoss")


def _revenue_duration_series(concept: str, annual: float) -> tuple[RawFact, ...]:
    return tuple(
        replace(fact, fact_id=f"{concept}:{fact.fact_id}", concept=concept)
        for fact in (
            _fact(annual, date(2025, 1, 1), date(2025, 12, 31), "FY"),
            _fact(70, date(2025, 1, 1), date(2025, 6, 30), "Q2"),
            _fact(90, date(2026, 1, 1), date(2026, 6, 30), "Q2"),
        )
    )


def test_revenues_fallback_rebuilds_ttm_from_one_concept() -> None:
    policy = next(item for item in accounting_evidence_policies() if item.metric_id == "revenue")
    preferred = _revenue_duration_series("RevenueFromContractWithCustomerExcludingAssessedTax", 130)
    aggregate = _revenue_duration_series("Revenues", 100)
    operating = _revenue_duration_series("OperatingIncomeLoss", 30)
    promoter = MultiPeriodFinancialPromoter()

    for facts in (operating + aggregate, operating + preferred[1:] + aggregate):
        promoted = promoter.promote(facts, policy=policy)
        assert promoted.value == 120
        assert promoted.inputs == tuple(item.fact_id for item in aggregate)
        assert promoted.period_start == date(2025, 7, 1)
        assert promoted.period_end == date(2026, 6, 30)

    assert promoter.promote(operating + preferred + aggregate, policy=policy).value == 150


def test_revenues_fallback_preserves_the_period_gap_without_a_complete_series() -> None:
    policy = next(item for item in accounting_evidence_policies() if item.metric_id == "revenue")
    preferred = _revenue_duration_series("RevenueFromContractWithCustomerExcludingAssessedTax", 130)
    aggregate = _revenue_duration_series("Revenues", 100)
    operating = _revenue_duration_series("OperatingIncomeLoss", 30)
    promoter = MultiPeriodFinancialPromoter()

    for facts in (operating + preferred[1:], operating + preferred[1:] + aggregate[:2]):
        with pytest.raises(FinancialPromotionError) as error:
            promoter.promote(facts, policy=policy)

        assert error.value.kind is FinancialPromotionFailureKind.PERIOD_COVERAGE_GAP


def test_revenues_fallback_does_not_bypass_ambiguous_preferred_facts() -> None:
    policy = next(item for item in accounting_evidence_policies() if item.metric_id == "revenue")
    preferred = _revenue_duration_series("RevenueFromContractWithCustomerExcludingAssessedTax", 130)
    aggregate = _revenue_duration_series("Revenues", 100)
    operating = _revenue_duration_series("OperatingIncomeLoss", 30)
    conflict = replace(preferred[0], fact_id="preferred:conflict", value=135)

    with pytest.raises(FinancialPromotionError) as error:
        MultiPeriodFinancialPromoter().promote(
            (*operating, *preferred, conflict, *aggregate), policy=policy
        )

    assert error.value.kind is FinancialPromotionFailureKind.AMBIGUOUS_CONTEXT


def test_promoter_uses_the_annual_period_preceding_the_latest_comparable_ytd_pair() -> None:
    facts = (
        replace(_fact(80, date(2020, 1, 1), date(2020, 12, 31), "FY"), fiscal_year=2020),
        replace(_fact(100, date(2021, 1, 1), date(2021, 12, 31), "FY"), fiscal_year=2021),
        replace(_fact(70, date(2021, 1, 1), date(2021, 9, 30), "Q3"), fiscal_year=2021),
        replace(_fact(90, date(2022, 1, 1), date(2022, 9, 30), "Q3"), fiscal_year=2022),
    )

    result = MultiPeriodFinancialPromoter().promote_ttm(facts, concept="OperatingIncomeLoss")

    assert result.value == 120


def test_declarative_policy_promotes_the_authorized_concept_only() -> None:
    policy = MetricPromotionPolicy(
        "ebit", ("OperatingIncomeLoss",), "USD", PromotionStrategy.TTM_DURATION
    )
    facts = (
        _fact(100, date(2022, 1, 1), date(2022, 12, 31), "FY"),
        _fact(70, date(2022, 1, 1), date(2022, 9, 30), "Q3"),
        _fact(90, date(2023, 1, 1), date(2023, 9, 30), "Q3"),
    )
    assert MultiPeriodFinancialPromoter().promote(facts, policy=policy).value == 120


@pytest.mark.parametrize(
    ("metric_id", "concept"),
    (
        ("income_tax_expense", "IncomeTaxExpenseBenefit"),
        (
            "pretax_income",
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        ),
    ),
)
def test_tax_duration_policies_promote_only_their_authorized_concept(
    metric_id: str, concept: str
) -> None:
    policy = MetricPromotionPolicy(metric_id, (concept,), "USD", PromotionStrategy.TTM_DURATION)
    facts = tuple(
        replace(item, concept=concept)
        for item in (
            _fact(100, date(2022, 1, 1), date(2022, 12, 31), "FY"),
            _fact(70, date(2022, 1, 1), date(2022, 9, 30), "Q3"),
            _fact(90, date(2023, 1, 1), date(2023, 9, 30), "Q3"),
        )
    )

    assert MultiPeriodFinancialPromoter().promote(facts, policy=policy).value == 120


@pytest.mark.parametrize(
    "changes",
    (
        {"unit": "EUR"},
        {"dimensions": ("segment",)},
    ),
)
def test_tax_duration_policy_rejects_wrong_unit_or_dimensional_evidence(
    changes: dict[str, object],
) -> None:
    policy = MetricPromotionPolicy(
        "income_tax_expense", ("IncomeTaxExpenseBenefit",), "USD", PromotionStrategy.TTM_DURATION
    )
    facts = tuple(
        replace(item, concept="IncomeTaxExpenseBenefit", **changes)
        for item in (
            _fact(100, date(2022, 1, 1), date(2022, 12, 31), "FY"),
            _fact(70, date(2022, 1, 1), date(2022, 9, 30), "Q3"),
            _fact(90, date(2023, 1, 1), date(2023, 9, 30), "Q3"),
        )
    )

    with pytest.raises(FinancialPromotionError):
        MultiPeriodFinancialPromoter().promote(facts, policy=policy)


@pytest.mark.parametrize(
    "changes",
    ({"unit": "EUR"}, {"dimensions": ("axis",)}, {"consolidated": False}, {"filing_form": "8-K"}),
)
def test_direct_instant_rejects_incompatible_facts(changes: dict[str, object]) -> None:
    policy = MetricPromotionPolicy(
        "cash", ("CashAndCashEquivalentsAtCarryingValue",), "USD", PromotionStrategy.DIRECT_INSTANT
    )
    with pytest.raises(FinancialPromotionError):
        MultiPeriodFinancialPromoter().promote((_instant(**changes),), policy=policy)


def test_direct_instant_promotes_one_unique_lineaged_fact() -> None:
    policy = MetricPromotionPolicy(
        "cash", ("CashAndCashEquivalentsAtCarryingValue",), "USD", PromotionStrategy.DIRECT_INSTANT
    )
    result = MultiPeriodFinancialPromoter().promote((_instant(),), policy=policy)
    assert result.value == 10 and result.filing.accession_number == "0000000000-25-000001"


def test_composite_instant_promotes_aapl_total_debt_with_each_source_lineage(
    aapl_companyfacts: dict[str, object],
) -> None:
    facts = extract_company_facts(aapl_companyfacts, source_identity="aapl-companyfacts")
    policy = MetricPromotionPolicy(
        "total_debt",
        ("LongTermDebtCurrent", "LongTermDebtNoncurrent"),
        "USD",
        PromotionStrategy.COMPOSITE_INSTANT,
        ("long-term-current", "long-term-noncurrent"),
    )

    result = MultiPeriodFinancialPromoter().promote(facts, policy=policy)

    assert result.value == 82_347_000_000
    assert result.period_end == date(2026, 6, 27)
    assert result.source_fact_ids == (
        "us-gaap:LongTermDebtCurrent:USD:89",
        "us-gaap:LongTermDebtNoncurrent:USD:89",
    )
    assert result.source_accessions == ("0000320193-26-000020", "0000320193-26-000020")


def test_operating_current_assets_falls_back_to_aggregate_current_receivables() -> None:
    endpoint = date(2025, 6, 30)
    policy = next(
        item
        for item in accounting_evidence_policies(
            opening_end=endpoint,
            closing_end=date(2026, 6, 30),
        )
        if item.metric_id == "operating_current_assets_opening"
    )

    receivables = _instant(
        fact_id="mo-receivables",
        concept="ReceivablesNetCurrent",
        value=241_000_000,
        end=endpoint,
        fiscal_year=2025,
        fiscal_period="Q2",
        filing_form="10-Q",
        accession="0000764180-25-000111",
        filing_date=date(2025, 7, 30),
    )
    inventory = _instant(
        fact_id="mo-inventory",
        concept="InventoryNet",
        value=1_016_000_000,
        end=endpoint,
        fiscal_year=2025,
        fiscal_period="Q2",
        filing_form="10-Q",
        accession="0000764180-25-000111",
        filing_date=date(2025, 7, 30),
    )

    result = MultiPeriodFinancialPromoter().promote(
        (receivables, inventory),
        policy=policy,
    )

    assert result.value == 1_257_000_000
    assert result.source_fact_ids == (
        "mo-receivables",
        "mo-inventory",
    )


def test_operating_current_assets_prefers_trade_accounts_receivable_when_present() -> None:
    endpoint = date(2025, 6, 30)
    policy = next(
        item
        for item in accounting_evidence_policies(
            opening_end=endpoint,
            closing_end=date(2026, 6, 30),
        )
        if item.metric_id == "operating_current_assets_opening"
    )

    accounts = _instant(
        fact_id="accounts-receivable",
        concept="AccountsReceivableNetCurrent",
        value=200,
        end=endpoint,
    )
    aggregate = _instant(
        fact_id="aggregate-receivables",
        concept="ReceivablesNetCurrent",
        value=250,
        end=endpoint,
    )
    inventory = _instant(
        fact_id="inventory",
        concept="InventoryNet",
        value=100,
        end=endpoint,
    )

    result = MultiPeriodFinancialPromoter().promote(
        (accounts, aggregate, inventory),
        policy=policy,
    )

    assert result.value == 300
    assert result.source_fact_ids == (
        "accounts-receivable",
        "inventory",
    )


def test_operating_current_assets_does_not_substitute_other_receivables_only() -> None:
    endpoint = date(2025, 6, 30)
    policy = next(
        item
        for item in accounting_evidence_policies(
            opening_end=endpoint,
            closing_end=date(2026, 6, 30),
        )
        if item.metric_id == "operating_current_assets_opening"
    )

    other_receivables = _instant(
        fact_id="other-receivables",
        concept="OtherReceivablesNetCurrent",
        value=241,
        end=endpoint,
    )
    inventory = _instant(
        fact_id="inventory",
        concept="InventoryNet",
        value=1_016,
        end=endpoint,
    )

    with pytest.raises(FinancialPromotionError):
        MultiPeriodFinancialPromoter().promote(
            (other_receivables, inventory),
            policy=policy,
        )


def test_derived_instant_promotes_aapl_operating_nwc_with_dependency_lineage(
    aapl_companyfacts: dict[str, object],
) -> None:
    facts = extract_company_facts(aapl_companyfacts, source_identity="aapl-companyfacts")
    operating_assets = MetricPromotionPolicy(
        "operating_current_assets",
        ("AccountsReceivableNetCurrent", "InventoryNet"),
        "USD",
        PromotionStrategy.COMPOSITE_INSTANT,
        ("trade-receivables", "inventory"),
    )
    operating_liabilities = MetricPromotionPolicy(
        "operating_current_liabilities",
        ("AccountsPayableCurrent",),
        "USD",
        PromotionStrategy.DIRECT_INSTANT,
    )
    policy = MetricPromotionPolicy(
        "net_working_capital",
        (),
        "USD",
        PromotionStrategy.DERIVED_INSTANT,
        dependencies=(operating_assets, operating_liabilities),
        derivation="net_working_capital",
    )

    result = MultiPeriodFinancialPromoter().promote(facts, policy=policy)

    assert result.value == -22_035_000_000
    assert result.period_end == date(2026, 6, 27)
    assert result.source_fact_ids == (
        "us-gaap:AccountsReceivableNetCurrent:USD:143",
        "us-gaap:InventoryNet:USD:143",
        "us-gaap:AccountsPayableCurrent:USD:141",
    )
    assert result.source_accessions == ("0000320193-26-000020",) * 3


def test_instant_context_pair_selects_one_compatible_opening_and_closing_fact() -> None:
    opening = _canonical_instant("opening", date(2025, 6, 28))
    closing = _canonical_instant("closing", date(2026, 6, 27))

    result = financial_promotion.select_instant_context_pair(
        (opening, closing),
        metric_id="net_working_capital",
        unit="USD",
        opening_end=opening.period_end,
        closing_end=closing.period_end,
    )

    assert result.opening.source_fact_ids == ("opening",)
    assert result.closing.source_fact_ids == ("closing",)


@pytest.mark.parametrize(
    "facts, opening_end, closing_end",
    (
        ((_canonical_instant("closing", date(2026, 6, 27)),), date(2025, 6, 28), date(2026, 6, 27)),
        ((_canonical_instant("opening", date(2025, 6, 28)),), date(2025, 6, 28), date(2026, 6, 27)),
        (
            (
                _canonical_instant("opening", date(2026, 6, 27)),
                _canonical_instant("closing", date(2025, 6, 28)),
            ),
            date(2026, 6, 27),
            date(2025, 6, 28),
        ),
        (
            (
                _canonical_instant("opening", date(2026, 6, 27)),
                _canonical_instant("closing", date(2026, 6, 27)),
            ),
            date(2026, 6, 27),
            date(2026, 6, 27),
        ),
    ),
)
def test_instant_context_pair_rejects_missing_or_nonascending_endpoints(
    facts: tuple[FinancialFact, ...], opening_end: date, closing_end: date
) -> None:
    with pytest.raises(FinancialPromotionError):
        financial_promotion.select_instant_context_pair(
            facts,
            metric_id="net_working_capital",
            unit="USD",
            opening_end=opening_end,
            closing_end=closing_end,
        )


@pytest.mark.parametrize("endpoint", ("opening", "closing"))
def test_instant_context_pair_rejects_ambiguous_endpoint(endpoint: str) -> None:
    opening = _canonical_instant("opening", date(2025, 6, 28))
    closing = _canonical_instant("closing", date(2026, 6, 27))
    duplicate = replace(opening if endpoint == "opening" else closing, id="duplicate")

    with pytest.raises(FinancialPromotionError):
        financial_promotion.select_instant_context_pair(
            (opening, closing, duplicate),
            metric_id="net_working_capital",
            unit="USD",
            opening_end=opening.period_end,
            closing_end=closing.period_end,
        )


@pytest.mark.parametrize(
    "closing",
    (
        _canonical_instant("closing", date(2026, 6, 27), unit="EUR"),
        _canonical_instant("closing", date(2026, 6, 27), method="sum of other components"),
    ),
)
def test_instant_context_pair_rejects_incompatible_unit_or_semantic_basis(
    closing: FinancialFact,
) -> None:
    opening = _canonical_instant("opening", date(2025, 6, 28))

    with pytest.raises(FinancialPromotionError):
        financial_promotion.select_instant_context_pair(
            (opening, closing),
            metric_id="net_working_capital",
            unit="USD",
            opening_end=opening.period_end,
            closing_end=closing.period_end,
        )


def _aapl_nwc_policy(end: date) -> MetricPromotionPolicy:
    operating_assets = MetricPromotionPolicy(
        "operating_current_assets",
        ("AccountsReceivableNetCurrent", "InventoryNet"),
        "USD",
        PromotionStrategy.COMPOSITE_INSTANT,
        ("trade-receivables", "inventory"),
        target_end=end,
    )
    operating_liabilities = MetricPromotionPolicy(
        "operating_current_liabilities",
        ("AccountsPayableCurrent",),
        "USD",
        PromotionStrategy.DIRECT_INSTANT,
        target_end=end,
    )
    return MetricPromotionPolicy(
        "net_working_capital",
        (),
        "USD",
        PromotionStrategy.DERIVED_INSTANT,
        dependencies=(operating_assets, operating_liabilities),
        derivation="net_working_capital",
        target_end=end,
    )


def _aapl_debt_policy(end: date) -> MetricPromotionPolicy:
    return MetricPromotionPolicy(
        "total_debt",
        ("LongTermDebtCurrent", "LongTermDebtNoncurrent"),
        "USD",
        PromotionStrategy.COMPOSITE_INSTANT,
        ("long-term-current", "long-term-noncurrent"),
        target_end=end,
    )


def test_instant_context_pair_promotes_real_aapl_nwc_and_debt_endpoints(
    aapl_companyfacts: dict[str, object],
) -> None:
    facts = extract_company_facts(aapl_companyfacts, source_identity="aapl-companyfacts")
    opening_end, closing_end = date(2025, 9, 27), date(2026, 6, 27)
    promoter = MultiPeriodFinancialPromoter()

    nwc = financial_promotion.select_instant_context_pair(
        (
            promoter.promote(facts, policy=_aapl_nwc_policy(opening_end)),
            promoter.promote(facts, policy=_aapl_nwc_policy(closing_end)),
        ),
        metric_id="net_working_capital",
        unit="USD",
        opening_end=opening_end,
        closing_end=closing_end,
    )
    debt = financial_promotion.select_instant_context_pair(
        (
            promoter.promote(facts, policy=_aapl_debt_policy(opening_end)),
            promoter.promote(facts, policy=_aapl_debt_policy(closing_end)),
        ),
        metric_id="total_debt",
        unit="USD",
        opening_end=opening_end,
        closing_end=closing_end,
    )

    assert (nwc.opening.value, nwc.closing.value) == (-24_365_000_000, -22_035_000_000)
    assert (debt.opening.value, debt.closing.value) == (90_678_000_000, 82_347_000_000)
    assert nwc.opening.source_accessions == ("0000320193-26-000020",) * 3
    assert debt.closing.source_accessions == ("0000320193-26-000020",) * 2


def test_accounting_evidence_policy_registry_covers_each_sec_derived_field_once() -> None:
    policies = financial_promotion.accounting_evidence_policies()
    expected_fields = {
        item.name for item in fields(AccountingEvidenceSpec)
    } - financial_promotion.ACCOUNTING_EVIDENCE_EXTERNAL_FIELDS

    coverage = financial_promotion.validate_accounting_evidence_policy_coverage(policies)

    assert set(coverage) == expected_fields
    assert len({policy.metric_id for policy in policies}) == len(policies)
    assert all(isinstance(policy.strategy, PromotionStrategy) for policy in policies)


def test_accounting_evidence_policy_registry_rejects_duplicate_or_unknown_dependencies() -> None:
    policies = financial_promotion.accounting_evidence_policies()

    duplicate = replace(
        policies[-1],
        metric_id=policies[0].metric_id,
    )
    with pytest.raises(
        FinancialPromotionError,
        match="duplicate accounting evidence policy",
    ):
        financial_promotion.validate_accounting_evidence_policy_coverage(
            policies[:-1] + (duplicate,)
        )

    unknown_dependency = MetricPromotionPolicy(
        "auxiliary_nwc",
        (),
        "USD",
        PromotionStrategy.DERIVED_INSTANT,
        dependencies=(
            MetricPromotionPolicy(
                "missing",
                ("MissingConcept",),
                "USD",
                PromotionStrategy.DIRECT_INSTANT,
            ),
        ),
        derivation="net_working_capital",
    )

    with pytest.raises(
        FinancialPromotionError,
        match="policy dependency has no declared canonical metric",
    ):
        financial_promotion.validate_accounting_evidence_policy_coverage(
            policies + (unknown_dependency,)
        )


def test_accounting_evidence_policy_registry_promotes_aapl_nwc_components_at_both_endpoints(
    aapl_companyfacts: dict[str, object],
) -> None:
    facts = extract_company_facts(
        aapl_companyfacts,
        source_identity="aapl-companyfacts",
    )

    opening_end = date(2025, 9, 27)
    closing_end = date(2026, 6, 27)

    policies = financial_promotion.accounting_evidence_policies(
        opening_end=opening_end,
        closing_end=closing_end,
    )
    by_metric = {policy.metric_id: policy for policy in policies}
    promoter = MultiPeriodFinancialPromoter()

    opening_assets = promoter.promote(
        facts,
        policy=by_metric["operating_current_assets_opening"],
    )
    opening_liabilities = promoter.promote(
        facts,
        policy=by_metric["operating_current_liabilities_opening"],
    )
    closing_assets = promoter.promote(
        facts,
        policy=by_metric["operating_current_assets_closing"],
    )
    closing_liabilities = promoter.promote(
        facts,
        policy=by_metric["operating_current_liabilities_closing"],
    )

    assert opening_assets.period_end == opening_end
    assert opening_liabilities.period_end == opening_end
    assert closing_assets.period_end == closing_end
    assert closing_liabilities.period_end == closing_end


def test_capital_cost_interest_policy_is_separate_from_accounting_registry() -> None:
    (policy,) = financial_promotion.capital_cost_evidence_policies()

    assert policy.metric_id == "interest_expense"
    assert policy.concepts == ("InterestExpense",)
    assert policy.unit == "USD"
    assert policy.strategy is PromotionStrategy.TTM_DURATION
    assert all(
        item.metric_id != "interest_expense"
        for item in financial_promotion.accounting_evidence_policies()
    )


def test_capital_cost_interest_policy_promotes_ttm_interest_expense() -> None:
    (policy,) = financial_promotion.capital_cost_evidence_policies()
    facts = tuple(
        replace(item, concept="InterestExpense")
        for item in (
            _fact(100, date(2022, 1, 1), date(2022, 12, 31), "FY"),
            _fact(70, date(2022, 1, 1), date(2022, 9, 30), "Q3"),
            _fact(90, date(2023, 1, 1), date(2023, 9, 30), "Q3"),
        )
    )

    result = MultiPeriodFinancialPromoter().promote(facts, policy=policy)

    assert result.value == 120


def test_ttm_duration_policy_rejects_result_that_misses_target_end() -> None:
    policy = MetricPromotionPolicy(
        "interest_expense",
        ("InterestExpense",),
        "USD",
        PromotionStrategy.TTM_DURATION,
        target_end=date(2023, 12, 31),
    )
    facts = tuple(
        replace(item, concept="InterestExpense")
        for item in (
            _fact(100, date(2022, 1, 1), date(2022, 12, 31), "FY"),
            _fact(70, date(2022, 1, 1), date(2022, 9, 30), "Q3"),
            _fact(90, date(2023, 1, 1), date(2023, 9, 30), "Q3"),
        )
    )

    with pytest.raises(FinancialPromotionError, match="duration target end mismatch"):
        MultiPeriodFinancialPromoter().promote(facts, policy=policy)


def test_promoter_prefers_newer_full_fiscal_year_over_older_reconstructed_ttm() -> None:
    facts = (
        _fact(100, date(2024, 7, 1), date(2025, 6, 30), "FY"),
        _fact(70, date(2024, 7, 1), date(2025, 3, 31), "Q3"),
        _fact(90, date(2025, 7, 1), date(2026, 3, 31), "Q3"),
        _fact(130, date(2025, 7, 1), date(2026, 6, 30), "FY"),
    )

    result = MultiPeriodFinancialPromoter().promote_ttm(
        facts,
        concept="OperatingIncomeLoss",
    )

    assert result.value == 130
    assert result.period_start == date(2025, 7, 1)
    assert result.period_end == date(2026, 6, 30)


def test_composite_duration_sums_complete_components_at_same_latest_endpoint() -> None:
    depreciation = (
        replace(
            _fact(100, date(2024, 7, 1), date(2025, 6, 30), "FY"),
            concept="Depreciation",
            fact_id="dep-fy25",
        ),
        replace(
            _fact(70, date(2024, 7, 1), date(2025, 3, 31), "Q3"),
            concept="Depreciation",
            fact_id="dep-q3-prior",
        ),
        replace(
            _fact(90, date(2025, 7, 1), date(2026, 3, 31), "Q3"),
            concept="Depreciation",
            fact_id="dep-q3-current",
        ),
        replace(
            _fact(130, date(2025, 7, 1), date(2026, 6, 30), "FY"),
            concept="Depreciation",
            fact_id="dep-fy26",
        ),
    )

    amortization = (
        replace(
            _fact(20, date(2024, 7, 1), date(2025, 6, 30), "FY"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-fy25",
        ),
        replace(
            _fact(15, date(2024, 7, 1), date(2025, 3, 31), "Q3"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-q3-prior",
        ),
        replace(
            _fact(18, date(2025, 7, 1), date(2026, 3, 31), "Q3"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-q3-current",
        ),
        replace(
            _fact(25, date(2025, 7, 1), date(2026, 6, 30), "FY"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-fy26",
        ),
    )

    policy = MetricPromotionPolicy(
        "depreciation_amortization",
        ("Depreciation", "AmortizationOfIntangibleAssets"),
        "USD",
        PromotionStrategy("COMPOSITE_DURATION"),
        component_coverages=("depreciation", "intangible_amortization"),
    )

    result = MultiPeriodFinancialPromoter().promote(
        depreciation + amortization,
        policy=policy,
    )

    assert result.value == 155
    assert result.period_start == date(2025, 7, 1)
    assert result.period_end == date(2026, 6, 30)
    assert set(result.inputs) == {"dep-fy26", "amort-fy26"}


def test_composite_duration_rejects_components_with_different_endpoints() -> None:
    depreciation = (
        replace(
            _fact(100, date(2024, 7, 1), date(2025, 6, 30), "FY"),
            concept="Depreciation",
            fact_id="dep-fy25",
        ),
        replace(
            _fact(70, date(2024, 7, 1), date(2025, 3, 31), "Q3"),
            concept="Depreciation",
            fact_id="dep-q3-prior",
        ),
        replace(
            _fact(90, date(2025, 7, 1), date(2026, 3, 31), "Q3"),
            concept="Depreciation",
            fact_id="dep-q3-current",
        ),
        replace(
            _fact(130, date(2025, 7, 1), date(2026, 6, 30), "FY"),
            concept="Depreciation",
            fact_id="dep-fy26",
        ),
    )

    amortization = (
        replace(
            _fact(20, date(2024, 7, 1), date(2025, 6, 30), "FY"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-fy25",
        ),
        replace(
            _fact(15, date(2024, 7, 1), date(2025, 3, 31), "Q3"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-q3-prior",
        ),
        replace(
            _fact(18, date(2025, 7, 1), date(2026, 3, 31), "Q3"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-q3-current",
        ),
    )

    policy = MetricPromotionPolicy(
        "depreciation_amortization",
        ("Depreciation", "AmortizationOfIntangibleAssets"),
        "USD",
        PromotionStrategy.COMPOSITE_DURATION,
        component_coverages=("depreciation", "intangible_amortization"),
    )

    with pytest.raises(
        FinancialPromotionError,
        match="incompatible composite duration periods",
    ):
        MultiPeriodFinancialPromoter().promote(
            depreciation + amortization,
            policy=policy,
        )


def test_accounting_registry_declares_ordered_alternatives_for_depreciation_amortization() -> None:
    policy = next(
        item
        for item in accounting_evidence_policies()
        if item.metric_id == "depreciation_amortization"
    )

    assert policy.strategy is PromotionStrategy.ALTERNATIVE
    assert len(policy.alternatives) == 2

    aggregate, composite = policy.alternatives

    assert aggregate.metric_id == "depreciation_amortization"
    assert aggregate.strategy is PromotionStrategy.TTM_DURATION
    assert aggregate.concepts == ("DepreciationDepletionAndAmortization",)

    assert composite.metric_id == "depreciation_amortization"
    assert composite.strategy is PromotionStrategy.COMPOSITE_DURATION
    assert composite.concepts == (
        "Depreciation",
        "AmortizationOfIntangibleAssets",
    )
    assert composite.component_coverages == (
        "depreciation",
        "intangible_amortization",
    )


def test_promoter_accepts_latest_full_fiscal_year_without_ytd_pair() -> None:
    facts = (
        _fact(100, date(2024, 7, 1), date(2025, 6, 30), "FY"),
        _fact(130, date(2025, 7, 1), date(2026, 6, 30), "FY"),
    )

    result = MultiPeriodFinancialPromoter().promote_ttm(
        facts,
        concept="OperatingIncomeLoss",
    )

    assert result.value == 130
    assert result.period_start == date(2025, 7, 1)
    assert result.period_end == date(2026, 6, 30)


def test_accounting_registry_distinguishes_ttm_opening_and_closing_instant_endpoints() -> None:
    opening_end = date(2025, 6, 30)
    closing_end = date(2026, 6, 30)

    policies = accounting_evidence_policies(
        opening_end=opening_end,
        closing_end=closing_end,
    )
    by_metric = {policy.metric_id: policy for policy in policies}

    assert by_metric["operating_current_assets_opening"].target_end == opening_end
    assert by_metric["operating_current_liabilities_opening"].target_end == opening_end
    assert by_metric["net_operating_assets_opening"].target_end == opening_end

    assert by_metric["operating_current_assets_closing"].target_end == closing_end
    assert by_metric["operating_current_liabilities_closing"].target_end == closing_end
    assert by_metric["net_operating_assets_closing"].target_end == closing_end

    assert by_metric["cash"].target_end == closing_end
    assert by_metric["marketable_securities"].target_end == closing_end
    assert by_metric["total_debt"].target_end == closing_end

    assert by_metric["valuation_shares"].target_end is None


def test_alternative_policy_falls_back_to_next_authorized_representation() -> None:
    depreciation = replace(
        _fact(130, date(2025, 7, 1), date(2026, 6, 30), "FY"),
        concept="Depreciation",
        fact_id="dep-fy26",
    )
    amortization = replace(
        _fact(25, date(2025, 7, 1), date(2026, 6, 30), "FY"),
        concept="AmortizationOfIntangibleAssets",
        fact_id="amort-fy26",
    )

    aggregate = MetricPromotionPolicy(
        "depreciation_amortization",
        ("DepreciationDepletionAndAmortization",),
        "USD",
        PromotionStrategy.TTM_DURATION,
    )
    composite = MetricPromotionPolicy(
        "depreciation_amortization",
        ("Depreciation", "AmortizationOfIntangibleAssets"),
        "USD",
        PromotionStrategy.COMPOSITE_DURATION,
        ("depreciation", "intangible_amortization"),
    )
    policy = MetricPromotionPolicy(
        "depreciation_amortization",
        (),
        "USD",
        PromotionStrategy("ALTERNATIVE"),
        alternatives=(aggregate, composite),
    )

    result = MultiPeriodFinancialPromoter().promote(
        (depreciation, amortization),
        policy=policy,
    )

    assert result.value == 155
    assert result.period_start == date(2025, 7, 1)
    assert result.period_end == date(2026, 6, 30)
    assert set(result.inputs) == {"dep-fy26", "amort-fy26"}


def test_marketable_securities_accepts_short_term_investments_only() -> None:
    policies = accounting_evidence_policies(
        opening_end=date(2025, 6, 30),
        closing_end=date(2026, 6, 30),
    )
    by_metric = {policy.metric_id: policy for policy in policies}

    for metric_id in (
        "marketable_securities_current",
        "marketable_securities_current_opening",
        "marketable_securities_opening",
        "marketable_securities",
    ):
        policy = by_metric[metric_id]

        assert policy.strategy is PromotionStrategy.ALTERNATIVE

        assert any(
            alternative.strategy is PromotionStrategy.DIRECT_INSTANT
            and alternative.concepts == ("ShortTermInvestments",)
            for alternative in policy.alternatives
        )

        assert all(
            "LongTermInvestments" not in alternative.concepts for alternative in policy.alternatives
        )


def test_net_intangibles_component_is_bound_to_closing_endpoint() -> None:
    closing_end = date(2026, 6, 30)

    policies = accounting_evidence_policies(
        opening_end=date(2025, 6, 30),
        closing_end=closing_end,
    )
    by_metric = {policy.metric_id: policy for policy in policies}

    assert by_metric["net_intangibles"].target_end == closing_end


def test_alternative_blocks_ambiguous_marketable_facts() -> None:
    policy = next(
        item
        for item in accounting_evidence_policies(closing_end=date(2025, 12, 31))
        if item.metric_id == "marketable_securities_current"
    )
    facts = (
        _instant(fact_id="marketable-a", concept="MarketableSecuritiesCurrent", value=10),
        _instant(fact_id="marketable-b", concept="MarketableSecuritiesCurrent", value=11),
        _instant(fact_id="short-term", concept="ShortTermInvestments", value=20),
    )
    promoter = MultiPeriodFinancialPromoter()
    expected = financial_promotion.FinancialPromotionFailureKind.AMBIGUOUS_CONTEXT

    with pytest.raises(FinancialPromotionError) as primary:
        promoter.promote(facts, policy=policy.alternatives[0])
    assert primary.value.kind is expected
    assert promoter.promote(facts, policy=policy.alternatives[1]).value == 20

    with pytest.raises(FinancialPromotionError) as combined:
        promoter.promote(facts, policy=policy)
    assert combined.value.kind is expected


def test_alternative_blocks_incompatible_component_periods() -> None:
    registered = next(
        item
        for item in accounting_evidence_policies()
        if item.metric_id == "depreciation_amortization"
    )
    aggregate, composite = registered.alternatives
    policy = replace(registered, alternatives=(composite, aggregate))
    facts = (
        replace(
            _fact(100, date(2025, 1, 1), date(2025, 12, 31), "FY"),
            concept="Depreciation",
            fact_id="dep-2025",
        ),
        replace(
            _fact(20, date(2026, 1, 1), date(2026, 12, 31), "FY"),
            concept="AmortizationOfIntangibleAssets",
            fact_id="amort-2026",
            fiscal_year=2026,
        ),
        replace(
            _fact(150, date(2026, 1, 1), date(2026, 12, 31), "FY"),
            concept="DepreciationDepletionAndAmortization",
            fact_id="aggregate-2026",
            fiscal_year=2026,
        ),
    )
    promoter = MultiPeriodFinancialPromoter()
    expected = financial_promotion.FinancialPromotionFailureKind.CANONICAL_INVARIANT

    with pytest.raises(FinancialPromotionError) as primary:
        promoter.promote(facts, policy=composite)
    assert primary.value.kind is expected
    assert promoter.promote(facts, policy=aggregate).value == 150

    with pytest.raises(FinancialPromotionError) as combined:
        promoter.promote(facts, policy=policy)
    assert combined.value.kind is expected


@pytest.mark.parametrize(
    ("metric_id", "endpoint"),
    (
        ("marketable_securities_current", date(2025, 12, 31)),
        ("marketable_securities", date(2025, 12, 31)),
        ("marketable_securities_current_opening", date(2024, 12, 31)),
        ("marketable_securities_opening", date(2024, 12, 31)),
    ),
)
def test_marketable_short_term_fallback_remains_available(metric_id: str, endpoint: date) -> None:
    policy = next(
        item
        for item in accounting_evidence_policies(
            opening_end=date(2024, 12, 31),
            closing_end=date(2025, 12, 31),
        )
        if item.metric_id == metric_id
    )
    fact = _instant(
        fact_id="short-term",
        concept="ShortTermInvestments",
        value=20,
        end=endpoint,
        fiscal_year=endpoint.year,
    )

    result = MultiPeriodFinancialPromoter().promote((fact,), policy=policy)

    assert result.value == 20
    assert result.period_end == endpoint
    assert result.id == "short-term"


_PRETAX_LEGACY = (
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
)
_PRETAX_EXCLUDING_EQUITY = (
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
    "MinorityInterestAndIncomeLossFromEquityMethodInvestments"
)


def _pretax_policy() -> MetricPromotionPolicy:
    return next(
        item
        for item in accounting_evidence_policies(closing_end=date(2026, 6, 30))
        if item.metric_id == "pretax_income"
    )


@pytest.mark.parametrize("concept", (_PRETAX_LEGACY, _PRETAX_EXCLUDING_EQUITY))
def test_pretax_registry_promotes_complete_single_concept(concept: str) -> None:
    series = _revenue_duration_series(concept, 100)
    promoted = MultiPeriodFinancialPromoter().promote(series, policy=_pretax_policy())
    assert promoted.concept == concept
    assert promoted.value == 120
    assert promoted.inputs == tuple(item.fact_id for item in series)


@pytest.mark.parametrize("offsets", ((1, 0, 0), (0, 1, 1), (0, 0, 0)))
def test_pretax_registry_reconciles_complete_representations(offsets: tuple[int, ...]) -> None:
    historical = _revenue_duration_series(_PRETAX_LEGACY, 100)
    alternate = tuple(
        replace(fact, value=fact.value + offset)
        for fact, offset in zip(
            _revenue_duration_series(_PRETAX_EXCLUDING_EQUITY, 100), offsets, strict=True
        )
    )
    promoter = MultiPeriodFinancialPromoter()
    if any(offsets):
        with pytest.raises(FinancialPromotionError) as error:
            promoter.promote(historical + alternate, policy=_pretax_policy())
        assert error.value.kind is FinancialPromotionFailureKind.AMBIGUOUS_CONTEXT
    else:
        assert promoter.promote(historical + alternate, policy=_pretax_policy()).concept == (
            _PRETAX_LEGACY
        )


@pytest.mark.parametrize(
    "case", ("mixed", "stale", "segment", "foreign_unit", "incompatible", "ambiguous")
)
def test_pretax_registry_rejects_incompatible_evidence(case: str) -> None:
    historical = _revenue_duration_series(_PRETAX_LEGACY, 100)
    alternate = _revenue_duration_series(_PRETAX_EXCLUDING_EQUITY, 100)
    facts = {
        "mixed": historical[1:] + alternate[:1],
        "stale": alternate[:1],
        "segment": tuple(replace(fact, dimensions=("segment",)) for fact in alternate),
        "foreign_unit": tuple(replace(fact, unit="EUR") for fact in alternate),
        "incompatible": _revenue_duration_series("OperatingIncomeLoss", 100),
        "ambiguous": historical + alternate + (replace(alternate[0], value=101),),
    }[case]
    with pytest.raises(FinancialPromotionError) as error:
        MultiPeriodFinancialPromoter().promote(facts, policy=_pretax_policy())
    if case == "ambiguous":
        assert error.value.kind is FinancialPromotionFailureKind.AMBIGUOUS_CONTEXT


def test_uber_reported_tax_basis_reconciles_to_consolidated_profit() -> None:
    fixture = Path(__file__).parent / "fixtures/sec_corpus/uber-pretax-companyfacts.json"
    payload = json.loads(fixture.read_text(encoding="utf-8"))
    source = payload["source_sha256"]
    assert payload["cik"] == 1543151
    closing_end = date(2026, 9, 30)
    policies = {
        policy.metric_id: policy for policy in accounting_evidence_policies(closing_end=closing_end)
    }
    promoter = MultiPeriodFinancialPromoter()
    facts = extract_company_facts(payload, source_identity=source, as_of=date(2026, 11, 27))
    pretax = promoter.promote(facts, policy=policies["pretax_income"])
    tax = promoter.promote(facts, policy=policies["income_tax_expense"])
    equity = promoter.promote_ttm(facts, concept="IncomeLossFromEquityMethodInvestments")
    profit = promoter.promote_ttm(facts, concept="ProfitLoss")

    assert pretax.concept == _PRETAX_EXCLUDING_EQUITY
    assert (pretax.value, tax.value, equity.value, profit.value) == (
        4_919_000_000,
        1_238_000_000,
        -97_000_000,
        3_584_000_000,
    )
    assert pretax.value - tax.value + equity.value == profit.value
    assert tax.value / pretax.value == pytest.approx(0.25167717)

    raw_by_id = {fact.fact_id: fact for fact in facts}
    for result in (pretax, tax, equity, profit):
        assert (result.period_start, result.period_end, result.unit) == (
            date(2025, 10, 1),
            closing_end,
            "USD",
        )
        inputs = tuple(raw_by_id[identifier] for identifier in result.inputs)
        assert tuple(fact.accession for fact in inputs) == (
            "0001543151-26-000015",
            "0001543151-26-000041",
            "0001543151-26-000041",
        )
        assert {fact.source_identity for fact in inputs} == {source}

    pre_filing_facts = extract_company_facts(
        payload, source_identity=source, as_of=date(2026, 11, 3)
    )
    with pytest.raises(FinancialPromotionError) as error:
        promoter.promote(pre_filing_facts, policy=policies["pretax_income"])
    assert error.value.kind is FinancialPromotionFailureKind.PERIOD_COVERAGE_GAP


def _endpoint_policy(metric: str) -> MetricPromotionPolicy:
    return next(
        policy
        for policy in accounting_evidence_policies(
            opening_end=date(2025, 9, 30), closing_end=date(2026, 9, 30)
        )
        if policy.metric_id == metric
    )


def _debt_evidence() -> tuple[RawFact, ...]:
    amounts = {
        "LongTermDebt": 15_664,
        "DebtInstrumentCarryingAmount": 15_787,
        "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet": 123,
        "CommercialPaper": 0,
    }
    return tuple(_balance_fact(concept, value) for concept, value in amounts.items())


def _balance_fact(concept: str, value: float, **changes: object) -> RawFact:
    return replace(
        _instant(
            fact_id=concept,
            concept=concept,
            value=value,
            end=date(2026, 9, 30),
            filing_date=date(2026, 11, 4),
            filing_form="10-Q",
            fiscal_period="Q3",
            fiscal_year=2026,
        ),
        **changes,
    )


def test_accounting_debt_accepts_verified_carrying_amount_with_lineage() -> None:
    evidence = _debt_evidence()
    result = MultiPeriodFinancialPromoter().promote(evidence, policy=_endpoint_policy("total_debt"))
    assert result.value == 15_664
    assert result.concept == "LongTermDebt"
    assert result.source_fact_ids == tuple(fact.fact_id for fact in evidence)
    assert result.source_accessions == tuple(fact.accession for fact in evidence)


@pytest.mark.parametrize("difference", (0, 1))
def test_accounting_debt_compares_aggregate_to_complete_components(difference: int) -> None:
    evidence = _debt_evidence() + (
        _balance_fact("LongTermDebtCurrent", 100),
        _balance_fact("LongTermDebtNoncurrent", 15_564 + difference),
    )
    evidence = tuple(
        replace(f, xbrl_value=Decimal(str(f.value)), xbrl_decimals="INF") for f in evidence
    )
    promoter = MultiPeriodFinancialPromoter()
    policy = _endpoint_policy("total_debt")
    if difference:
        with pytest.raises(FinancialPromotionError) as error:
            promoter.promote(evidence, policy=policy)
        assert error.value.kind is FinancialPromotionFailureKind.AMBIGUOUS_CONTEXT
    else:
        result = promoter.promote(evidence, policy=policy)
        assert result.value == 15_664
        assert "LongTermDebt" not in result.source_fact_ids


@pytest.mark.parametrize(
    "case",
    (
        "paper_missing",
        "paper_positive",
        "other_borrowings",
        "missing_cost",
        "other_filing",
        "gross_conflict",
        "aggregate_conflict",
        "partial_conflict",
        "dimension",
        "currency",
        "stale",
        "future",
    ),
)
def test_accounting_debt_rejects_unproven_aggregate(case: str) -> None:
    aggregate, gross, costs, paper = _debt_evidence()
    evidence = {
        "paper_missing": (aggregate, gross, costs),
        "paper_positive": (aggregate, gross, costs, replace(paper, value=10)),
        "other_borrowings": (*_debt_evidence(), _balance_fact("ShortTermBorrowings", 10)),
        "missing_cost": (aggregate, gross, paper),
        "other_filing": (aggregate, gross, replace(costs, accession="different"), paper),
        "gross_conflict": (aggregate, replace(gross, value=15_788), costs, paper),
        "aggregate_conflict": (*_debt_evidence(), replace(aggregate, value=15_665)),
        "partial_conflict": (*_debt_evidence(), _balance_fact("LongTermDebtNoncurrent", 16_000)),
        "dimension": (replace(aggregate, dimensions=("axis",)), gross, costs, paper),
        "currency": (replace(aggregate, unit="EUR"), gross, costs, paper),
        "stale": (replace(aggregate, end=date(2025, 9, 30)), gross, costs, paper),
        "future": tuple(
            f
            for f in (replace(aggregate, filing_date=date(2026, 12, 1)), gross, costs, paper)
            if f.filing_date <= date(2026, 11, 27)
        ),
    }[case]
    with pytest.raises(FinancialPromotionError):
        MultiPeriodFinancialPromoter().promote(evidence, policy=_endpoint_policy("total_debt"))


@pytest.mark.parametrize(
    ("metric", "endpoint"),
    (("net_ppe_opening", date(2025, 9, 30)), ("net_ppe", date(2026, 9, 30))),
)
def test_accounting_ppe_requires_exact_date_and_approved_basis(metric: str, endpoint: date) -> None:
    standard = "PropertyPlantAndEquipmentNet"
    lease_inclusive = (
        "PropertyPlantAndEquipmentAndFinanceLeaseRightOfUseAsset"
        "AfterAccumulatedDepreciationAndAmortization"
    )
    policy = _endpoint_policy(metric)
    promoter = MultiPeriodFinancialPromoter()
    exact = _balance_fact(standard, 10, end=endpoint)
    stale = replace(exact, end=date(2024, 9, 30))
    wrong_basis = _balance_fact(lease_inclusive, 14, end=endpoint)
    assert policy.target_end == endpoint
    assert promoter.promote((stale, exact), policy=policy).value == 10
    for fact in (stale, wrong_basis, replace(exact, dimensions=("axis",))):
        with pytest.raises(FinancialPromotionError):
            promoter.promote((fact,), policy=policy)


def test_accounting_historical_debt_requires_coverage_for_reported_paper() -> None:
    current = _balance_fact("LongTermDebtCurrent", 100)
    noncurrent = _balance_fact("LongTermDebtNoncurrent", 500)
    paper = _balance_fact("CommercialPaper", 10)
    promoter = MultiPeriodFinancialPromoter()
    policy = _endpoint_policy("total_debt")

    assert promoter.promote((current, noncurrent), policy=policy).value == 600
    assert promoter.promote((current, noncurrent, paper), policy=policy).value == 610
    with pytest.raises(FinancialPromotionError) as error:
        promoter.promote(
            (current, noncurrent, replace(paper, accession="different")), policy=policy
        )
    assert error.value.kind is FinancialPromotionFailureKind.AMBIGUOUS_CONTEXT


def test_accounting_debt_coalesces_repeated_same_filing_observations() -> None:
    evidence = _debt_evidence()
    duplicate = replace(evidence[0], fact_id="reported-in-debt-note")
    promoter = MultiPeriodFinancialPromoter()
    policy = _endpoint_policy("total_debt")
    first = promoter.promote((*evidence, duplicate), policy=policy)
    second = promoter.promote((duplicate, *evidence), policy=policy)
    assert first == second
    assert first.value == 15_664


@pytest.fixture(scope="module")
def gate_remediation_facts() -> tuple[RawFact, ...]:
    path = Path(__file__).parent / "fixtures/sec_corpus/AAPL/companyfacts.json"
    return (
        extract_company_facts(
            json.loads(path.read_bytes()), source_identity="fixture", as_of=date(2026, 11, 27)
        )
        + aapl_debt_observations()
    )


def _gate_replacing_closing_debt(facts, replacement):
    from qhapaq_finance.sec_canonical_gate import evaluate_sec_canonical_gate

    closing = date(2026, 6, 27)
    debt_concepts = {
        "LongTermDebt",
        "LongTermDebtCurrent",
        "LongTermDebtNoncurrent",
        "CommercialPaper",
        "DebtInstrumentCarryingAmount",
        "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet",
        "ShortTermBorrowings",
        "DebtCurrent",
        "ShortTermDebtCurrent",
        "ShortTermBankLoansAndNotesPayable",
    }
    retained = tuple(f for f in facts if f.end != closing or f.concept not in debt_concepts)
    additions = tuple(replace(f, end=closing) for f in replacement)
    return evaluate_sec_canonical_gate(retained + additions)


@pytest.mark.parametrize("reported_paper", (None, 10))
def test_gate_blocks_long_term_debt_conflict_even_with_paper(
    gate_remediation_facts, reported_paper
):
    aggregate, gross, costs, paper = _debt_evidence()
    balance = (
        aggregate,
        gross,
        costs,
        *((replace(paper, value=reported_paper),) if reported_paper is not None else ()),
        _balance_fact("LongTermDebtCurrent", 100),
        _balance_fact("LongTermDebtNoncurrent", 100),
    )
    result = _gate_replacing_closing_debt(
        gate_remediation_facts,
        tuple(replace(f, xbrl_value=Decimal(str(f.value)), xbrl_decimals="INF") for f in balance),
    )
    assert result.snapshot is None
    assert result.reason.value == "AMBIGUOUS_CONTEXT"
    assert result.diagnostic.metric_id == "total_debt"


@pytest.mark.parametrize(
    "concept", ("DebtCurrent", "ShortTermDebtCurrent", "ShortTermBankLoansAndNotesPayable")
)
def test_gate_blocks_unreconciled_additional_current_debt(gate_remediation_facts, concept):
    result = _gate_replacing_closing_debt(
        gate_remediation_facts, (*_debt_evidence(), _balance_fact(concept, 40))
    )
    assert result.snapshot is None
    assert result.reason.value == "AMBIGUOUS_CONTEXT"
    assert result.diagnostic.metric_id == "total_debt"


def test_gate_accepts_reconciled_long_term_and_separate_paper(gate_remediation_facts):
    aggregate, gross, costs, paper = _debt_evidence()
    result = _gate_replacing_closing_debt(
        gate_remediation_facts,
        (
            aggregate,
            gross,
            costs,
            replace(paper, value=10),
            _balance_fact("LongTermDebtCurrent", 100),
            _balance_fact("LongTermDebtNoncurrent", 15_564),
        ),
    )
    assert result.snapshot is not None, result
    assert result.snapshot.debt == 15_674


@pytest.mark.parametrize(
    ("older_accession", "newer_accession"),
    (("z-older", "a-newer"), ("a-older", "z-newer")),
)
def test_gate_debt_uses_latest_available_complete_context(
    gate_remediation_facts, older_accession, newer_accession
):
    def components(accession, filed, current, noncurrent, paper):
        return tuple(
            _balance_fact(
                concept,
                value,
                accession=accession,
                filing_date=filed,
                fact_id=f"{accession}:{concept}",
            )
            for concept, value in (
                ("LongTermDebtCurrent", current),
                ("LongTermDebtNoncurrent", noncurrent),
                ("CommercialPaper", paper),
            )
        )

    older = components(older_accession, date(2026, 11, 4), 10, 100, 35)
    newer = components(newer_accession, date(2026, 11, 5), 20, 80, 0)
    result = _gate_replacing_closing_debt(gate_remediation_facts, older + newer)
    assert result.snapshot is not None, result
    assert result.snapshot.debt == 100


def test_gate_pretax_ignores_other_currency_before_checking_conflicts(gate_remediation_facts):
    from qhapaq_finance.sec_canonical_gate import evaluate_sec_canonical_gate

    baseline = evaluate_sec_canonical_gate(gate_remediation_facts)
    assert baseline.snapshot is not None, baseline
    legacy = tuple(f for f in gate_remediation_facts if f.concept == _PRETAX_LEGACY)
    assert legacy
    alternative = tuple(
        replace(f, concept=_PRETAX_EXCLUDING_EQUITY, fact_id=f"alternative:{f.fact_id}")
        for f in legacy
    )
    eligible = gate_remediation_facts + alternative
    assert evaluate_sec_canonical_gate(eligible).snapshot == baseline.snapshot
    current = next(f for f in alternative if f.end == date(2026, 6, 27))
    conflict = replace(current, value=current.value + 1, fact_id="additional-currency")
    result = evaluate_sec_canonical_gate((*eligible, replace(conflict, unit="EUR")))
    assert result.snapshot == baseline.snapshot, result
    result = evaluate_sec_canonical_gate(
        (*eligible, replace(current, unit="EUR"), replace(conflict, unit="EUR"))
    )
    assert result.snapshot == baseline.snapshot, result
    assert evaluate_sec_canonical_gate((*eligible, conflict)).snapshot is None


@pytest.mark.parametrize("later_filing", (False, True))
def test_gate_debt_requires_unambiguous_context_and_explicit_paper(
    gate_remediation_facts, later_filing
):
    older = (
        _balance_fact("LongTermDebtCurrent", 10),
        _balance_fact("LongTermDebtNoncurrent", 100),
        _balance_fact("CommercialPaper", 35),
    )
    newer = tuple(
        replace(
            f,
            accession="later",
            filing_date=date(2026, 11, 5 if later_filing else 4),
            value=f.value + 1,
        )
        for f in older[:2]
    )
    result = _gate_replacing_closing_debt(gate_remediation_facts, older + newer)
    assert result.snapshot is None
    assert result.reason.value == "AMBIGUOUS_CONTEXT"
    assert result.diagnostic.metric_id == "total_debt"


@pytest.mark.parametrize("paper", (None, 0, 10))
@pytest.mark.parametrize(
    ("aggregate", "precision", "expected_debt"),
    ((15_664, None, None), (15_664, "INF", None), (200, None, 200), (200, -1, 200), (210, -1, 207)),
)
def test_gate_reconciles_long_term_debt_without_promotion_schedule(
    gate_remediation_facts, paper, aggregate, precision, expected_debt
):
    reported = _balance_fact("LongTermDebt", aggregate)
    components = (
        _balance_fact("LongTermDebtCurrent", 100),
        _balance_fact("LongTermDebtNoncurrent", (expected_debt or 200) - 100),
    )
    balance = (reported, *components)
    if precision is not None:
        balance = tuple(
            replace(
                f,
                xbrl_value=Decimal(str(f.value)),
                xbrl_decimals=precision if f is reported else "INF",
            )
            for f in balance
        )
    result = _gate_replacing_closing_debt(
        gate_remediation_facts,
        (*balance, *((_balance_fact("CommercialPaper", paper),) if paper is not None else ())),
    )
    if expected_debt is None:
        assert result.snapshot is None
        assert result.diagnostic.metric_id == "total_debt"
        assert result.reason.value == (
            "REQUIRED_COMPONENT_MISSING" if precision is None else "AMBIGUOUS_CONTEXT"
        )
    else:
        assert result.snapshot is not None, result
        assert result.snapshot.debt == expected_debt + (paper or 0)


def test_aapl_companyfacts_alone_do_not_prove_reconciliation():
    from qhapaq_finance.sec_canonical_gate import evaluate_sec_canonical_gate

    raw = extract_company_facts(
        json.loads(
            (Path(__file__).parent / "fixtures/sec_corpus/AAPL/companyfacts.json").read_bytes()
        ),
        source_identity="fixture",
        as_of=date(2026, 11, 27),
    )
    result = evaluate_sec_canonical_gate(raw)
    assert result.snapshot is None
    assert result.reason.value == "REQUIRED_COMPONENT_MISSING"
    assert result.diagnostic.metric_id == "total_debt"


def test_gate_aapl_debt_reconciles_at_both_ends_with_original_precision(gate_remediation_facts):
    from qhapaq_finance.sec_canonical_gate import evaluate_sec_canonical_gate

    result = evaluate_sec_canonical_gate(gate_remediation_facts)
    assert result.snapshot is not None, result
    assert result.snapshot.debt == 84_344_000_000
    assert result.snapshot.working_capital_version == "legacy"


def test_gate_preserves_precise_components_when_coarser_aggregate_is_also_promotable(
    gate_remediation_facts,
):
    facts = (
        ("LongTermDebt", 210, -1),
        ("DebtInstrumentCarryingAmount", 220, "INF"),
        ("DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet", 10, "INF"),
        ("LongTermDebtCurrent", 100, "INF"),
        ("LongTermDebtNoncurrent", 107, "INF"),
        ("CommercialPaper", 0, "INF"),
    )
    result = _gate_replacing_closing_debt(
        gate_remediation_facts,
        tuple(
            _balance_fact(concept, amount, xbrl_value=Decimal(amount), xbrl_decimals=precision)
            for concept, amount, precision in facts
        ),
    )
    assert result.snapshot is not None, result
    assert result.snapshot.debt == 207


@pytest.mark.parametrize(
    "changes",
    (
        {"dimensions": ("instrument",), "consolidated": False},
        {"unit": "EUR"},
        {"filing_date": date(2026, 6, 26)},
        {"concept": "FinanceLeaseLiability"},
    ),
)
def test_gate_does_not_compare_debt_from_a_different_perimeter(gate_remediation_facts, changes):
    unrelated = replace(_balance_fact("LongTermDebt", 15_664), **changes)
    result = _gate_replacing_closing_debt(
        gate_remediation_facts,
        (
            unrelated,
            _balance_fact("LongTermDebtCurrent", 100),
            _balance_fact("LongTermDebtNoncurrent", 100),
            _balance_fact("CommercialPaper", 10),
        ),
    )
    assert result.snapshot is not None, result
    assert result.snapshot.debt == 210
