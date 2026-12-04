"""DEMO_ONLY reference eligibility over frozen SEC Company Facts and attestations."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from enum import Enum
from zoneinfo import ZoneInfo

from qhapaq_finance.diamond.canonical_json import normalize_decimal, sha256_canonical_json
from qhapaq_finance.diamond.providers.sec_evidence import filtered_companyfacts
from qhapaq_finance.financial_canonicalization import RawFact, extract_company_facts

_EASTERN = ZoneInfo("America/New_York")


def _utc(value: datetime) -> datetime:
    # A regional wall time in a DST fold or gap requires an explicit offset.
    if (
        value.utcoffset() is None
        or value.utcoffset() != value.replace(fold=1 - value.fold).utcoffset()
    ):
        raise ValueError("timestamp requires an unambiguous UTC offset")
    return value.astimezone(timezone.utc)


def _cik(value: object) -> str:
    if not isinstance(value, (str, int)) or not re.fullmatch(r"[0-9]{1,10}", str(value)):
        raise ValueError("invalid CIK")
    if int(value) == 0:
        raise ValueError("invalid CIK")
    return str(value).zfill(10)


def _validate_accession(accession: str) -> None:
    if not re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession):
        raise ValueError("invalid SEC accession")


class TemporalPolicy(str, Enum):
    STRICT_V1 = "sec-strict-v1"
    SYNTHETIC_TEST_V1 = "sec-synthetic-test-v1"


@dataclass(frozen=True, slots=True)
class ResearchContext:
    """The SEC cutoff falls on the supplied Eastern civil date.

    Exchange calendars, holidays and close times belong to a later increment.
    This context validates civil-date consistency only.
    """

    session_date: date
    information_cutoff_at: datetime
    execution_started_at: datetime
    policy: TemporalPolicy = TemporalPolicy.STRICT_V1

    def __post_init__(self) -> None:
        object.__setattr__(self, "information_cutoff_at", _utc(self.information_cutoff_at))
        object.__setattr__(self, "execution_started_at", _utc(self.execution_started_at))
        if self.information_cutoff_at.astimezone(_EASTERN).date() != self.session_date:
            raise ValueError("session_date must match the Eastern civil date of the cutoff")
        if self.execution_started_at <= self.information_cutoff_at:
            raise ValueError("execution must start after the information cutoff")
        if not isinstance(self.policy, TemporalPolicy):
            raise ValueError("unknown temporal policy")


@dataclass(frozen=True, slots=True, order=True)
class ArtifactRef:
    identity: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.identity.strip() or not re.fullmatch(r"[a-f0-9]{64}", self.sha256):
            raise ValueError("artifact requires an identity and lowercase SHA-256 hash")


@dataclass(frozen=True, slots=True, order=True)
class FilingTiming:
    cik: str
    accession: str
    filing_date: date
    accepted_at: datetime
    acceptance_source: ArtifactRef

    def __post_init__(self) -> None:
        object.__setattr__(self, "cik", _cik(self.cik))
        _validate_accession(self.accession)
        object.__setattr__(self, "accepted_at", _utc(self.accepted_at))


@dataclass(frozen=True, slots=True, order=True)
class AvailabilityProof:
    """Attested upper bound on public availability for an exact artifact version.

    The caller authenticates the source, binds it to these exact bytes and supplies
    a validated conservative upper bound. A capture time can bound availability
    while first diffusion remains unknown. Given a verified uncertainty interval,
    use its latest plausible instant. Omit the proof if no defensible bound exists.
    UTC normalization only checks offset ambiguity. Source precision and authenticity
    must be established at ingestion before constructing this object.
    """

    cik: str
    accession: str
    subject: ArtifactRef
    public_by: datetime
    source: ArtifactRef
    synthetic: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "cik", _cik(self.cik))
        _validate_accession(self.accession)
        object.__setattr__(self, "public_by", _utc(self.public_by))


class DecisionReason(str, Enum):
    ELIGIBLE = "eligible"
    OUT_OF_SCOPE = "out_of_scope"
    UNKNOWN_ACCESSION = "unknown_accession"
    CIK_MISMATCH = "cik_mismatch"
    CONTRADICTORY_EVIDENCE = "contradictory_evidence"
    ACCEPTED_AFTER_CUTOFF = "accepted_after_cutoff"
    MISSING_PUBLIC_AVAILABILITY = "missing_public_availability"
    PUBLIC_AVAILABILITY_NOT_PROVEN_BY_CUTOFF = "public_availability_not_proven_by_cutoff"


@dataclass(frozen=True, slots=True)
class EligibilityDecision:
    fact: RawFact
    reason: DecisionReason
    accepted_at: datetime | None = None
    public_by: datetime | None = None


@dataclass(frozen=True, slots=True)
class AuditInventory:
    companyfacts: ArtifactRef
    filings: tuple[FilingTiming, ...]
    availability: tuple[AvailabilityProof, ...]


@dataclass(frozen=True, slots=True)
class EligibilityResult:
    """Decisions are ordered by semantic digest, with locator ties within a blob.

    RawFact.fact_id and source_identity describe physical positions and bytes.
    Downstream selection, promotion and persisted replay remain integration work.
    """

    cik: str
    context: ResearchContext
    decisions: tuple[EligibilityDecision, ...]
    semantic_revision_sha256: str
    audit_inventory: AuditInventory

    @property
    def eligible_facts(self) -> tuple[RawFact, ...]:
        return tuple(row.fact for row in self.decisions if row.reason is DecisionReason.ELIGIBLE)


def _decide(
    fact: RawFact,
    context: ResearchContext,
    timings: Sequence[FilingTiming],
    proofs: Sequence[AvailabilityProof],
    *,
    known_accession: bool,
    in_scope: bool,
    latest_linked_acceptance: datetime | None,
) -> EligibilityDecision:
    if not in_scope:
        return EligibilityDecision(fact, DecisionReason.OUT_OF_SCOPE)
    if not timings:
        reason = (
            DecisionReason.CIK_MISMATCH if known_accession else DecisionReason.UNKNOWN_ACCESSION
        )
        return EligibilityDecision(fact, reason)
    timestamps = {(row.filing_date, row.accepted_at) for row in timings}
    if len(timestamps) != 1 or timings[0].filing_date != fact.filing_date:
        return EligibilityDecision(fact, DecisionReason.CONTRADICTORY_EVIDENCE)
    accepted_at = timings[0].accepted_at
    public_by = min((proof.public_by for proof in proofs), default=None)
    cutoff = context.information_cutoff_at
    if public_by is not None and (
        public_by < accepted_at
        or (latest_linked_acceptance is not None and public_by < latest_linked_acceptance)
    ):
        reason = DecisionReason.CONTRADICTORY_EVIDENCE
    elif accepted_at > cutoff:
        reason = DecisionReason.ACCEPTED_AFTER_CUTOFF
    elif public_by is None:
        reason = DecisionReason.MISSING_PUBLIC_AVAILABILITY
    elif public_by > cutoff:
        reason = DecisionReason.PUBLIC_AVAILABILITY_NOT_PROVEN_BY_CUTOFF
    else:
        reason = DecisionReason.ELIGIBLE
    return EligibilityDecision(fact, reason, accepted_at, public_by)


def _instant(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _semantic_id(decision: EligibilityDecision) -> str:
    fact = decision.fact
    return sha256_canonical_json(
        (
            fact.taxonomy,
            fact.concept,
            fact.unit,
            normalize_decimal(fact.value),
            fact.period_kind.value,
            fact.start.isoformat() if fact.start else None,
            fact.end.isoformat(),
            fact.fiscal_year,
            fact.fiscal_period,
            fact.filing_form,
            fact.accession,
            fact.filing_date.isoformat(),
            fact.dimensions,
            fact.consolidated,
            decision.reason.value,
            _instant(decision.accepted_at),
            _instant(decision.public_by),
        )
    )


def evaluate_companyfacts(
    context: ResearchContext,
    cik: str,
    artifact: ArtifactRef,
    content: bytes,
    filings: tuple[FilingTiming, ...],
    availability: tuple[AvailabilityProof, ...] = (),
) -> EligibilityResult:
    """Intersect Diamond's existing SEC fact scope with timestamp eligibility.

    The provider filter supplies the date, form and consolidation restrictions.
    The unfiltered observations supply linked accessions for exact-version
    chronology, including rows outside that scope. Chronology can only be
    checked against supplied filing times.
    """
    cik = _cik(cik)
    if hashlib.sha256(content).hexdigest() != artifact.sha256:
        raise ValueError("Company Facts hash mismatch")
    payload: object = json.loads(content)
    if not isinstance(payload, dict) or _cik(payload.get("cik")) != cik:
        raise ValueError("Company Facts CIK mismatch")

    known_accessions = {row.accession for row in filings}
    timings_by_accession: dict[str, list[FilingTiming]] = {}
    for filing in filings:
        if filing.cik == cik:
            timings_by_accession.setdefault(filing.accession, []).append(filing)
    proofs_by_accession: dict[str, list[AvailabilityProof]] = {}
    for proof in availability:
        permitted = not proof.synthetic or context.policy is TemporalPolicy.SYNTHETIC_TEST_V1
        if permitted and proof.cik == cik and proof.subject == artifact:
            proofs_by_accession.setdefault(proof.accession, []).append(proof)

    facts = extract_company_facts(payload, source_identity=artifact.sha256)
    in_scope_ids = {
        fact.fact_id
        for fact in filtered_companyfacts(
            payload, source_identity=artifact.sha256, as_of=context.session_date
        )
    }
    linked_accessions = {fact.accession for fact in facts}
    latest_linked_acceptance = max(
        (
            filing.accepted_at
            for accession in linked_accessions
            for filing in timings_by_accession.get(accession, ())
        ),
        default=None,
    )
    decisions = [
        _decide(
            fact,
            context,
            timings_by_accession.get(fact.accession, []),
            proofs_by_accession.get(fact.accession, []),
            known_accession=fact.accession in known_accessions,
            in_scope=fact.fact_id in in_scope_ids,
            latest_linked_acceptance=latest_linked_acceptance,
        )
        for fact in facts
    ]
    keyed_decisions = [(_semantic_id(row), row) for row in decisions]
    keyed_decisions.sort(key=lambda item: (item[0], item[1].fact.fact_id))
    semantic_ids = [
        digest for digest, row in keyed_decisions if row.reason is DecisionReason.ELIGIBLE
    ]
    revision = sha256_canonical_json(
        (context.policy.value, cik, context.information_cutoff_at.isoformat(), semantic_ids)
    )
    inventory = AuditInventory(
        artifact, tuple(sorted(set(filings))), tuple(sorted(set(availability)))
    )
    return EligibilityResult(
        cik, context, tuple(row for _, row in keyed_decisions), revision, inventory
    )
