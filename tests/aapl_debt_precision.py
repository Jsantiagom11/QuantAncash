"""Debt observations excerpted from the two original AAPL Forms 10-Q."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from qhapaq_finance.financial_canonicalization import PeriodKind, RawFact


def aapl_debt_observations() -> tuple[RawFact, ...]:
    path = Path(__file__).parent / "fixtures/sec_corpus/aapl-debt-precision.json"
    return tuple(
        RawFact(
            fact_id=observation["fact_id"],
            taxonomy="us-gaap",
            concept=observation["concept"],
            value=float(observation["value"]),
            unit=filing["unit"],
            period_kind=PeriodKind.INSTANT,
            start=None,
            end=date.fromisoformat(filing["end"]),
            fiscal_year=date.fromisoformat(filing["end"]).year,
            fiscal_period=filing["fiscal_period"],
            filing_form=filing["form"],
            accession=filing["accession"],
            filing_date=date.fromisoformat(filing["filing_date"]),
            source_identity=filing["sha256"],
            xbrl_value=Decimal(observation["value"]),
            xbrl_decimals=observation["decimals"],
        )
        for filing in json.loads(path.read_bytes())
        for observation in filing["observations"]
    )


def aapl_opening_fixture() -> bytes:
    import gzip
    from hashlib import sha256

    path = Path(__file__).parent / "fixtures/sec_corpus/aapl-20250628.htm.gz"
    fixture = gzip.decompress(path.read_bytes())
    assert sha256(fixture).hexdigest() == (
        "ec86034c4029ea892d587f95cf5c9c2e3a08228929fbabf269dec3c1cb26d768"
    )
    return fixture


def install_aapl_opening_fixture(issuer_root: Path) -> Path:
    from hashlib import sha256

    accession = "0000320193-25-000073"
    relative = Path(f"filings/{accession}/filing-artifact/aapl-20250628.htm")
    target = issuer_root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = aapl_opening_fixture()
    target.write_bytes(payload)
    manifest_path = issuer_root / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest["artifacts"].append(
        {
            "artifact_kind": "filing-artifact",
            "ticker": "AAPL",
            "cik": "0000320193",
            "accession": accession,
            "form": "10-Q",
            "filed": "2025-08-01",
            "filing_date": "2025-08-01",
            "report_date": "2025-06-28",
            "path": relative.as_posix(),
            "sha256": sha256(payload).hexdigest(),
            "byte_size": len(payload),
        }
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return target
