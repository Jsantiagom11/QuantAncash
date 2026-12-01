from dataclasses import replace
from pathlib import Path

import pytest

import qhapaq_finance.accounting as accounting
from qhapaq_finance.accounting import AccountingError, AccountingSnapshot
from qhapaq_finance.analysis import CompanyIdentity
from qhapaq_finance.evidence import EvidenceError, load_facts, reconstruct_ttm
from qhapaq_finance.local_sec_corpus import LocalSecCorpus
from qhapaq_finance.qcom_case import QCOM_AS_OF, _accounting_snapshot

ROOT = Path(__file__).parents[1]
EVIDENCE = ROOT / "data/research/qcom/financial-evidence.json"


def test_evidence_normalizes_to_complete_ttm_accounting_snapshot() -> None:
    snapshot = _accounting_snapshot(load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF))

    assert snapshot.period_label == "TTM"
    assert snapshot.revenue == 44_069
    assert snapshot.ebit == 10_220
    assert snapshot.nopat == pytest.approx(8_380.4)
    assert snapshot.depreciation_amortization == 1_934
    assert snapshot.capex == 1_858
    assert snapshot.change_in_working_capital == 475
    assert snapshot.fcff == pytest.approx(7_981.4)
    assert snapshot.cash == 4_533
    assert snapshot.debt == 15_270
    assert snapshot.valuation_shares == 1_050
    assert snapshot.invested_capital is not None
    assert snapshot.invested_capital.opening.top_down.value == pytest.approx(37_429)
    assert snapshot.invested_capital.closing.top_down.value == pytest.approx(37_404)
    assert snapshot.invested_capital.average == pytest.approx(37_416.5)
    assert "ebit_fy25" in snapshot.source_lineage


def test_promoted_evidence_translates_to_accounting_evidence_spec() -> None:
    source = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)

    facts = {
        "revenue": source["revenue_fy25"],
        "ebit": source["ebit_fy25"],
        "depreciation_amortization": source["da_fy25"],
        "capex": source["capex_fy25"],
        "income_tax_expense": replace(
            source["revenue_fy25"],
            id="income_tax_expense",
        ),
        "pretax_income": replace(
            source["ebit_fy25"],
            id="pretax_income",
        ),
        "operating_current_assets_opening": replace(
            source["ar_q3fy26"],
            id="operating_current_assets_opening",
        ),
        "operating_current_liabilities_opening": replace(
            source["ap_q3fy26"],
            id="operating_current_liabilities_opening",
        ),
        "operating_current_assets_closing": replace(
            source["ar_q3fy26"],
            id="operating_current_assets_closing",
        ),
        "operating_current_liabilities_closing": replace(
            source["ap_q3fy26"],
            id="operating_current_liabilities_closing",
        ),
        "net_operating_assets_opening": replace(
            source["net_operating_assets_q3fy26"],
            id="net_operating_assets_opening",
        ),
        "net_operating_assets_closing": replace(
            source["net_operating_assets_q3fy26"],
            id="net_operating_assets_closing",
        ),
        "cash": source["cash_q3fy26"],
        "marketable_securities": source["marketable_securities_q3fy26"],
        "total_debt": source["long_term_debt_q3fy26"],
        "valuation_shares": source["shares_cover_q3fy26"],
    }

    spec = accounting.accounting_evidence_spec_from_promoted_facts(facts)

    assert spec.operating_nwc_opening_assets == ("operating_current_assets_opening",)
    assert spec.operating_nwc_opening_liabilities == ("operating_current_liabilities_opening",)
    assert spec.operating_nwc_closing_assets == ("operating_current_assets_closing",)
    assert spec.operating_nwc_closing_liabilities == ("operating_current_liabilities_closing",)
    assert spec.net_operating_assets_opening == ("net_operating_assets_opening",)
    assert spec.net_operating_assets_closing == ("net_operating_assets_closing",)
    assert spec.require_ttm_endpoint_alignment is True


def test_promoted_evidence_adapter_fails_closed_when_a_canonical_metric_is_missing() -> None:
    with pytest.raises(AccountingError, match="missing promoted accounting metric"):
        accounting.accounting_evidence_spec_from_promoted_facts({})


def test_local_sec_corpus_promotes_aapl_to_accounting_evidence_spec(
    aapl_sec_corpus_root: Path,
) -> None:
    facts, spec = accounting.promote_local_sec_accounting_evidence(
        LocalSecCorpus(aapl_sec_corpus_root),
        CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None),
    )

    assert facts["cash"].source_accessions
    assert spec.cash == ("cash",)
    assert spec.debt == ("total_debt",)


def test_local_sec_corpus_promotes_aapl_to_accounting_snapshot(
    aapl_sec_corpus_root: Path,
) -> None:
    facts, spec = accounting.promote_local_sec_accounting_evidence(
        LocalSecCorpus(aapl_sec_corpus_root),
        CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None),
    )

    snapshot = accounting.normalize_accounting_snapshot(facts, spec=spec, tax_rate=None)

    assert snapshot.cash is not None


def test_local_sec_corpus_promotes_aapl_effective_tax_rate_from_compatible_ttm_facts(
    aapl_sec_corpus_root: Path,
) -> None:
    facts, spec = accounting.promote_local_sec_accounting_evidence(
        LocalSecCorpus(aapl_sec_corpus_root),
        CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None),
    )

    snapshot = accounting.normalize_accounting_snapshot(facts, spec=spec, tax_rate=None)

    assert facts["income_tax_expense"].period_end == facts["pretax_income"].period_end
    assert snapshot.income_tax_expense == pytest.approx(26_976_000_000)
    assert snapshot.pretax_income == pytest.approx(155_906_000_000)
    assert snapshot.tax_rate == pytest.approx(26_976_000_000 / 155_906_000_000)
    assert "income_tax_expense" in snapshot.source_lineage
    assert "pretax_income" in snapshot.source_lineage


def test_accounting_fails_closed_when_required_evidence_is_missing() -> None:
    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    facts.pop("capex_9m26")
    with pytest.raises(AccountingError, match="missing evidence for capex"):
        _accounting_snapshot(facts)


def test_accounting_never_treats_an_unknown_tax_basis_as_zero() -> None:
    snapshot = _accounting_snapshot(load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF))
    unknown_tax = replace(snapshot, tax_rate=None)
    assert unknown_tax.nopat is None
    assert unknown_tax.fcff is None


def test_accounting_normalizes_negative_raw_capex_to_positive_cash_use() -> None:
    snapshot = _accounting_snapshot(load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF))
    assert snapshot.capex == 1_858


def test_accounting_rejects_raw_capex_with_the_wrong_declared_sign() -> None:
    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    malformed = dict(facts)
    malformed["capex_fy25"] = replace(malformed["capex_fy25"], value=1_192)
    with pytest.raises(AccountingError, match="negative_cash_outflow"):
        _accounting_snapshot(malformed)


def test_accounting_rejects_negative_normalized_capex_cash_use() -> None:
    snapshot = _accounting_snapshot(load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF))
    with pytest.raises(AccountingError, match="capex_cash_use"):
        AccountingSnapshot(**{**snapshot.__dict__, "capex": -1.0})


def test_accounting_rejects_mismatched_flow_end_and_share_scale() -> None:
    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    wrong_end = dict(facts)
    wrong_end["revenue_9m26"] = replace(wrong_end["revenue_9m26"], period_end=QCOM_AS_OF)
    with pytest.raises(EvidenceError, match="not comparable"):
        _accounting_snapshot(wrong_end)

    wrong_shares = dict(facts)
    wrong_shares["shares_cover_q3fy26"] = replace(
        wrong_shares["shares_cover_q3fy26"], unit="shares"
    )
    with pytest.raises(AccountingError, match="share-count scale"):
        _accounting_snapshot(wrong_shares)


def test_accounting_rejects_valid_six_month_balance_sheets_for_ttm_working_capital() -> None:
    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    mismatched = dict(facts)
    for identifier in (
        "ar_fy25",
        "inventory_fy25",
        "ap_fy25",
        "accruals_fy25",
        "net_operating_assets_fy25",
    ):
        mismatched[identifier] = replace(mismatched[identifier], period_end=QCOM_AS_OF)
    with pytest.raises(AccountingError, match="opening balance-sheet date"):
        from qhapaq_finance.accounting import normalize_accounting_snapshot
        from qhapaq_finance.qcom_case import QCOM_ACCOUNTING_SPEC

        normalize_accounting_snapshot(
            mismatched,
            spec=replace(QCOM_ACCOUNTING_SPEC, require_ttm_endpoint_alignment=True),
            tax_rate=0.18,
        )


def test_accounting_rejects_basic_shares_mislabeled_as_diluted() -> None:
    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    # The QCOM mapping is explicitly a current-common-share basis. Declaring its
    # cover-page fact to be diluted weighted-average shares must fail closed.
    from qhapaq_finance.qcom_case import QCOM_ACCOUNTING_SPEC

    bad_spec = replace(QCOM_ACCOUNTING_SPEC, valuation_share_basis="diluted_weighted_average")
    with pytest.raises(AccountingError, match="does not match its declared basis"):
        from qhapaq_finance.accounting import normalize_accounting_snapshot

        normalize_accounting_snapshot(facts, spec=bad_spec, tax_rate=0.18)


def test_ttm_rejects_unit_mismatch_and_nonfinite_evidence() -> None:
    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    with pytest.raises(EvidenceError, match="one unit"):
        reconstruct_ttm(
            annual=facts["revenue_fy25"],
            prior_ytd=replace(facts["revenue_9m25"], unit="EUR million"),
            current_ytd=facts["revenue_9m26"],
            identifier="bad-unit",
        )
    with pytest.raises(EvidenceError, match="finite"):
        replace(facts["revenue_fy25"], value=float("nan"))


def test_local_sec_accounting_derives_balance_sheet_endpoints_from_ttm_period(
    aapl_sec_corpus_root: Path,
) -> None:
    from datetime import timedelta

    facts, spec = accounting.promote_local_sec_accounting_evidence(
        LocalSecCorpus(aapl_sec_corpus_root),
        CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None),
    )

    revenue = facts["revenue"]
    assert revenue.period_start is not None

    opening_end = revenue.period_start - timedelta(days=1)
    closing_end = revenue.period_end

    assert facts["operating_current_assets_opening"].period_end == opening_end
    assert facts["operating_current_liabilities_opening"].period_end == opening_end

    assert facts["operating_current_assets_closing"].period_end == closing_end
    assert facts["operating_current_liabilities_closing"].period_end == closing_end

    assert facts["cash"].period_end == closing_end
    assert facts["marketable_securities"].period_end == closing_end
    assert facts["total_debt"].period_end == closing_end

    # AAPL lacks a homogeneous opening/closing NOA representation for this TTM.
    assert "net_operating_assets_opening" not in facts
    assert "net_operating_assets_closing" not in facts
    assert spec.net_operating_assets_opening == ()
    assert spec.net_operating_assets_closing == ()


def test_accounting_snapshot_can_omit_invested_capital_when_noa_pair_is_unavailable() -> None:
    from dataclasses import replace

    from qhapaq_finance.qcom_case import QCOM_ACCOUNTING_SPEC

    facts = load_facts(EVIDENCE, ROOT, as_of=QCOM_AS_OF)
    spec = replace(
        QCOM_ACCOUNTING_SPEC,
        net_operating_assets_opening=(),
        net_operating_assets_closing=(),
    )

    snapshot = accounting.normalize_accounting_snapshot(
        facts,
        spec=spec,
        tax_rate=0.18,
    )

    assert snapshot.invested_capital is None
    assert snapshot.change_in_working_capital == 475
    assert snapshot.fcff == pytest.approx(7_981.4)


def test_aapl_financing_identity_remains_complete_when_opening_intangibles_are_missing(
    aapl_sec_corpus_root: Path,
) -> None:
    facts, spec = accounting.promote_local_sec_accounting_evidence(
        LocalSecCorpus(aapl_sec_corpus_root),
        CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None),
    )

    snapshot = accounting.normalize_accounting_snapshot(facts, spec=spec, tax_rate=None)

    assert snapshot.invested_capital is not None
    assert snapshot.invested_capital.opening.top_down.value == pytest.approx(34_542_000_000)
    assert snapshot.invested_capital.closing.top_down.value == pytest.approx(45_347_000_000)
    assert snapshot.invested_capital.average == pytest.approx(39_944_500_000)
    assert snapshot.invested_capital.opening.bottom_up is not None
    assert snapshot.invested_capital.opening.bottom_up.components["net_intangibles"].value is None


def test_ttm_preserves_promoted_full_fiscal_year_window() -> None:
    from datetime import date
    from pathlib import Path

    from qhapaq_finance.accounting import TtmFactSpec, _ttm
    from qhapaq_finance.evidence import (
        EvidenceKind,
        FilingRef,
        FinancialFact,
        PeriodKind,
    )

    fact = FinancialFact(
        id="revenue-fy26",
        concept="RevenueFromContractWithCustomerExcludingAssessedTax",
        value=331_839_000_000.0,
        unit="USD",
        kind=EvidenceKind.FACT,
        period_kind=PeriodKind.DURATION,
        period_start=date(2025, 7, 1),
        period_end=date(2026, 6, 30),
        fiscal_year=2026,
        fiscal_period="FY",
        filing=FilingRef(
            "0001193125-26-323660",
            "10-K",
            date(2026, 7, 29),
            Path("."),
            "sha",
        ),
        locator="diagnostic",
        method="canonical SEC company facts",
    )

    result = _ttm(
        {"revenue": fact},
        TtmFactSpec("revenue", "revenue", "revenue"),
        "revenue",
    )

    assert result.value == fact.value
    assert result.period_start == date(2025, 7, 1)
    assert result.period_end == date(2026, 6, 30)
    assert result.inputs == (fact.id,)


@pytest.mark.parametrize(
    ("available", "missing"),
    (
        ((), "total_debt"),
        (("0000320193-25-000073",), "total_debt"),
        (("0000320193-26-000020",), "total_debt_opening"),
        (("0000320193-25-000073", "0000320193-26-000020"), None),
    ),
)
def test_local_aapl_precision_requires_both_eligible_ends(
    aapl_sec_corpus_root, tmp_path, available, missing
):
    import json
    import shutil
    from datetime import date

    root = tmp_path / "offline"
    relative = Path("data/cache/sec_corpus_live/AAPL")
    shutil.copytree(aapl_sec_corpus_root / relative, root / relative)
    manifest_path = root / relative / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    targets = {"0000320193-25-000073", "0000320193-26-000020"}
    manifest["artifacts"] = [
        row for row in manifest["artifacts"] if row["accession"] not in targets - set(available)
    ]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    identity = CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None)
    corpus = LocalSecCorpus(root)
    if missing is not None:
        with pytest.raises(accounting.AccountingEvidenceGap) as error:
            accounting.promote_local_sec_accounting_evidence(corpus, identity)
        assert error.value.metric_id == missing
        assert error.value.target_end == (
            date(2025, 6, 28) if missing.endswith("opening") else date(2026, 6, 27)
        )
        assert error.value.required_accession == (
            "0000320193-25-000073" if missing.endswith("opening") else "0000320193-26-000020"
        )
    else:
        facts, spec = accounting.promote_local_sec_accounting_evidence(corpus, identity)
        snapshot = accounting.normalize_accounting_snapshot(facts, spec=spec, tax_rate=None)
        assert snapshot.debt == 84_344_000_000
        assert snapshot.working_capital_version == "legacy"
        assert {"f-198", "f-202"} <= set(facts["total_debt"].source_fact_ids)
        assert {"f-199", "f-203"} <= set(facts["total_debt_opening"].source_fact_ids)


@pytest.mark.parametrize("tampering", ("checksum", "context"))
def test_local_aapl_precision_rejects_unverifiable_original(
    aapl_sec_corpus_root, tmp_path, tampering
):
    import hashlib
    import json
    import shutil

    from qhapaq_finance.local_sec_corpus import LocalSecCorpusError

    relative = Path("data/cache/sec_corpus_live/AAPL")
    issuer = tmp_path / relative
    shutil.copytree(aapl_sec_corpus_root / relative, issuer)
    manifest_path = issuer / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    record = next(
        row for row in manifest["artifacts"] if row["accession"] == "0000320193-25-000073"
    )
    path = issuer / record["path"]
    if tampering == "checksum":
        path.write_bytes(b"corrupt")
    else:
        other = issuer / "filings/0000320193-26-000020/filing-artifact/aapl-20260627.htm"
        content = other.read_bytes()
        path.write_bytes(content)
        record["sha256"] = hashlib.sha256(content).hexdigest()
        record["byte_size"] = len(content)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    identity = CompanyIdentity("AAPL", None, None, None, None, None, "0000320193", None)
    with pytest.raises(
        LocalSecCorpusError, match="checksum mismatch|precision artifact verification"
    ):
        accounting.promote_local_sec_accounting_evidence(LocalSecCorpus(tmp_path), identity)
