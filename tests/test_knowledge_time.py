import hashlib
import json
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from qhapaq_finance.diamond.providers.sec_evidence import filtered_companyfacts
from qhapaq_finance.knowledge_time import (
    ArtifactRef,
    AvailabilityProof,
    DecisionReason,
    EligibilityResult,
    FilingTiming,
    ResearchContext,
    TemporalPolicy,
    evaluate_companyfacts,
)

FIXTURES = Path(__file__).parent / "fixtures/sec_corpus"
CIK = "0001543151"
ACCESSION = "0001543151-26-000015"
ACCEPTED = datetime.fromisoformat("2026-02-13T21:08:17+00:00")
CLOSE = datetime.fromisoformat("2026-02-13T16:00:00-05:00")
SYNTHETIC_PUBLIC = ACCEPTED + timedelta(seconds=10)
SECOND = timedelta(seconds=1)
COMPANYFACTS = ArtifactRef(
    "uber-pretax-companyfacts.json",
    "a06220e5506fea4d9dec150368be09a4d543ca7691beec0d4d74c0d8e41c4535",
)


@pytest.fixture
def content() -> bytes:
    return (FIXTURES / COMPANYFACTS.identity).read_bytes()


@pytest.fixture
def timing() -> FilingTiming:
    encoded = (FIXTURES / "uber-2025-acceptance.json").read_bytes()
    digest = "99820d0c100be0b5f2340cb599202ceaaf8e5f29e0be560ef088ab6a65bdf903"
    assert hashlib.sha256(encoded).hexdigest() == digest
    index = json.loads(encoded)
    assert index["cik"] == CIK
    assert index["accession"] == ACCESSION
    accepted = datetime.fromisoformat(index["accepted_local"]).replace(
        tzinfo=ZoneInfo(index["accepted_timezone"])
    )
    assert accepted == ACCEPTED
    return FilingTiming(
        CIK,
        ACCESSION,
        date.fromisoformat(index["filing_date"]),
        accepted,
        ArtifactRef("uber-2025-acceptance.json", digest),
    )


def context(cutoff: datetime, *, synthetic: bool = False) -> ResearchContext:
    return ResearchContext(
        date(2026, 2, 13),
        cutoff,
        SYNTHETIC_PUBLIC + SECOND,
        TemporalPolicy.SYNTHETIC_TEST_V1 if synthetic else TemporalPolicy.STRICT_V1,
    )


def test_uber_legacy_provider(content: bytes) -> None:
    assert hashlib.sha256(content).hexdigest() == COMPANYFACTS.sha256
    counts = []
    for day in (12, 13, 14):
        facts = filtered_companyfacts(
            json.loads(content), source_identity=COMPANYFACTS.sha256, as_of=date(2026, 2, day)
        )
        counts.append(sum(fact.accession == ACCESSION for fact in facts))
    assert counts == [0, 4, 4]


@pytest.mark.parametrize(
    ("cutoff", "reason"),
    [
        (CLOSE, DecisionReason.ACCEPTED_AFTER_CUTOFF),
        (ACCEPTED - SECOND, DecisionReason.ACCEPTED_AFTER_CUTOFF),
        (ACCEPTED, DecisionReason.MISSING_PUBLIC_AVAILABILITY),
    ],
)
def test_uber_strict_exclusion(
    content: bytes,
    timing: FilingTiming,
    cutoff: datetime,
    reason: DecisionReason,
) -> None:
    result = evaluate_companyfacts(context(cutoff), CIK, COMPANYFACTS, content, (timing,))
    assert not result.eligible_facts
    assert [row.reason for row in result.decisions if row.fact.accession == ACCESSION] == [
        reason
    ] * 4


def synthetic_proof(filing: FilingTiming, artifact: ArtifactRef) -> AvailabilityProof:
    return AvailabilityProof(
        filing.cik,
        filing.accession,
        artifact,
        SYNTHETIC_PUBLIC,
        ArtifactRef("synthetic-diffusion-event", hashlib.sha256(b"synthetic").hexdigest()),
        synthetic=True,
    )


def test_uber_synthetic_boundary(content: bytes, timing: FilingTiming) -> None:
    content = target_observations(content)
    artifact = artifact_for(content)
    proofs = (synthetic_proof(timing, artifact),)
    counts = []
    for cutoff in (SYNTHETIC_PUBLIC - SECOND, SYNTHETIC_PUBLIC, SYNTHETIC_PUBLIC + SECOND):
        result = evaluate_companyfacts(
            replace(
                context(SYNTHETIC_PUBLIC, synthetic=True),
                information_cutoff_at=cutoff,
                execution_started_at=SYNTHETIC_PUBLIC + 2 * SECOND,
            ),
            CIK,
            artifact,
            content,
            (timing,),
            proofs,
        )
        counts.append(len(result.eligible_facts))
        if cutoff < SYNTHETIC_PUBLIC:
            assert {row.reason for row in result.decisions if row.fact.accession == ACCESSION} == {
                DecisionReason.PUBLIC_AVAILABILITY_NOT_PROVEN_BY_CUTOFF
            }
    assert counts == [0, 4, 4]
    strict = evaluate_companyfacts(
        context(SYNTHETIC_PUBLIC), CIK, artifact, content, (timing,), proofs
    )
    assert not strict.eligible_facts


def test_rejects_ambiguous_naive_and_noncausal_timestamps() -> None:
    ambiguous = datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/New_York"))
    for invalid in (ACCEPTED.replace(tzinfo=None), ambiguous, ambiguous.replace(fold=1)):
        with pytest.raises(ValueError, match="timestamp"):
            context(invalid)
    with pytest.raises(ValueError, match="execution"):
        replace(context(SYNTHETIC_PUBLIC), execution_started_at=SYNTHETIC_PUBLIC)
    assert context(CLOSE).information_cutoff_at.tzinfo is timezone.utc


def test_identity_and_contradictions(content: bytes, timing: FilingTiming) -> None:
    ctx = context(SYNTHETIC_PUBLIC, synthetic=True)
    with pytest.raises(ValueError, match="hash"):
        evaluate_companyfacts(ctx, CIK, COMPANYFACTS, content + b" ", (timing,))
    with pytest.raises(ValueError, match="CIK"):
        evaluate_companyfacts(ctx, "0000000001", COMPANYFACTS, content, (timing,))

    def reasons(
        filings: tuple[FilingTiming, ...],
        proofs: tuple[AvailabilityProof, ...] = (),
    ) -> set[DecisionReason]:
        result = evaluate_companyfacts(ctx, CIK, COMPANYFACTS, content, filings, proofs)
        return {row.reason for row in result.decisions if row.fact.accession == ACCESSION}

    assert reasons(()) == {DecisionReason.UNKNOWN_ACCESSION}
    assert reasons((replace(timing, cik="0000000001"),)) == {DecisionReason.CIK_MISMATCH}
    assert reasons((timing, replace(timing, accepted_at=ACCEPTED + SECOND))) == {
        DecisionReason.CONTRADICTORY_EVIDENCE
    }
    proof = synthetic_proof(timing, COMPANYFACTS)
    assert reasons((timing,), (replace(proof, public_by=ACCEPTED - SECOND),)) == {
        DecisionReason.CONTRADICTORY_EVIDENCE
    }
    assert reasons((timing,), (replace(proof, subject=timing.acceptance_source),)) == {
        DecisionReason.MISSING_PUBLIC_AVAILABILITY
    }


def target_observations(content: bytes) -> bytes:
    payload = json.loads(content)
    for concepts in payload["facts"].values():
        for concept in concepts.values():
            for unit, rows in concept["units"].items():
                concept["units"][unit] = [row for row in rows if row["accn"] == ACCESSION]
    return json.dumps(payload).encode()


def artifact_for(content: bytes) -> ArtifactRef:
    return replace(COMPANYFACTS, sha256=hashlib.sha256(content).hexdigest())


def test_rejects_cutoff_on_another_eastern_date() -> None:
    ctx = context(SYNTHETIC_PUBLIC)
    with pytest.raises(ValueError, match="session_date"):
        replace(ctx, session_date=date(2026, 2, 14))
    utc_next_day = datetime(2026, 2, 14, 1, tzinfo=timezone.utc)
    assert replace(
        ctx, information_cutoff_at=utc_next_day, execution_started_at=utc_next_day + SECOND
    ).session_date == date(2026, 2, 13)


@pytest.mark.parametrize("change", [{"end": "2026-02-14"}, {"form": "8-K"}])
def test_out_of_scope_even_with_compatible_timing(
    content: bytes, timing: FilingTiming, change: dict[str, str]
) -> None:
    payload = json.loads(target_observations(content))
    units = next(iter(payload["facts"]["us-gaap"].values()))["units"]["USD"]
    units[0].update(change)
    encoded = json.dumps(payload).encode()
    artifact = artifact_for(encoded)
    result = evaluate_companyfacts(
        context(SYNTHETIC_PUBLIC, synthetic=True),
        CIK,
        artifact,
        encoded,
        (timing,),
        (synthetic_proof(timing, artifact),),
    )
    assert len(result.eligible_facts) == 3
    assert [row.reason for row in result.decisions].count(DecisionReason.OUT_OF_SCOPE) == 1
    assert {fact.fact_id for fact in result.eligible_facts} == {
        fact.fact_id
        for fact in filtered_companyfacts(
            payload, source_identity=artifact.sha256, as_of=result.context.session_date
        )
    }


def test_strict_controlled_trust_boundary_and_version_binding(
    content: bytes, timing: FilingTiming
) -> None:
    encoded = target_observations(content)
    artifact = artifact_for(encoded)
    # Inject a proof as if the caller had authenticated it. This is test data.
    proof = AvailabilityProof(
        CIK,
        ACCESSION,
        artifact,
        SYNTHETIC_PUBLIC,
        ArtifactRef("controlled-test-capture", hashlib.sha256(b"test capture").hexdigest()),
    )
    for cutoff, expected in (
        (SYNTHETIC_PUBLIC - SECOND, DecisionReason.PUBLIC_AVAILABILITY_NOT_PROVEN_BY_CUTOFF),
        (SYNTHETIC_PUBLIC, DecisionReason.ELIGIBLE),
    ):
        result = evaluate_companyfacts(context(cutoff), CIK, artifact, encoded, (timing,), (proof,))
        assert [row.reason for row in result.decisions] == [expected] * 4

    changed = encoded + b" "
    changed_result = evaluate_companyfacts(
        context(SYNTHETIC_PUBLIC), CIK, artifact_for(changed), changed, (timing,), (proof,)
    )
    assert [row.reason for row in changed_result.decisions] == [
        DecisionReason.MISSING_PUBLIC_AVAILABILITY
    ] * 4


def test_public_by_uses_the_conservative_bound(content: bytes, timing: FilingTiming) -> None:
    encoded = target_observations(content)
    artifact = artifact_for(encoded)
    proof = synthetic_proof(timing, artifact)
    with pytest.raises(ValueError, match="timestamp"):
        replace(proof, public_by=proof.public_by.replace(tzinfo=None))
    # The caller has a verified interval straddling the cutoff and supplies its end.
    upper_bound = replace(proof, public_by=proof.public_by + SECOND)
    result = evaluate_companyfacts(
        context(SYNTHETIC_PUBLIC, synthetic=True),
        CIK,
        artifact,
        encoded,
        (timing,),
        (upper_bound,),
    )
    assert [row.reason for row in result.decisions] == [
        DecisionReason.PUBLIC_AVAILABILITY_NOT_PROVEN_BY_CUTOFF
    ] * 4
    assert all(row.public_by == upper_bound.public_by for row in result.decisions)


@pytest.mark.parametrize("synthetic", [False, True])
def test_exact_version_conflicts_with_later_linked_acceptance(
    content: bytes, timing: FilingTiming, synthetic: bool
) -> None:
    later = replace(
        timing,
        accession="0001543151-26-000041",
        filing_date=date(2026, 11, 4),
        accepted_at=datetime(2026, 11, 4, 21, tzinfo=timezone.utc),
    )
    proof = replace(synthetic_proof(timing, COMPANYFACTS), synthetic=synthetic)
    result = evaluate_companyfacts(
        context(SYNTHETIC_PUBLIC, synthetic=synthetic),
        CIK,
        COMPANYFACTS,
        content,
        (timing, later),
        (proof,),
    )
    assert {row.reason for row in result.decisions if row.fact.accession == ACCESSION} == {
        DecisionReason.CONTRADICTORY_EVIDENCE
    }
    assert not result.eligible_facts


def test_permutations_preserve_semantics_and_canonical_order(
    content: bytes, timing: FilingTiming
) -> None:
    payload = json.loads(target_observations(content))
    units = next(iter(payload["facts"]["us-gaap"].values()))["units"]["USD"]
    units.append(dict(units[0], val=units[0]["val"] + 1))
    encoded = json.dumps(payload).encode()
    artifact = artifact_for(encoded)
    ctx = context(SYNTHETIC_PUBLIC, synthetic=True)

    def evaluate(data: bytes, *, reverse_attestations: bool = False) -> EligibilityResult:
        subject = artifact_for(data)
        # Controlled inputs for each serialization exercise only determinism.
        proof = synthetic_proof(timing, subject)
        proofs = (proof, replace(proof, public_by=proof.public_by + SECOND))
        filings = (timing, replace(timing, acceptance_source=proof.source))
        if reverse_attestations:
            proofs = proofs[::-1]
            filings = filings[::-1]
        return evaluate_companyfacts(ctx, CIK, subject, data, filings, proofs)

    base = evaluate(encoded)
    assert base.audit_inventory.companyfacts == artifact
    assert len(base.eligible_facts) == 5
    assert base == evaluate(encoded, reverse_attestations=True)
    replay = evaluate_companyfacts(
        replace(ctx, execution_started_at=ctx.execution_started_at + timedelta(days=365)),
        CIK,
        artifact,
        encoded,
        base.audit_inventory.filings,
        base.audit_inventory.availability,
    )
    assert replay.semantic_revision_sha256 == base.semantic_revision_sha256

    payload = json.loads(encoded)
    for concept in payload["facts"]["us-gaap"].values():
        for rows in concept["units"].values():
            rows.reverse()
    reordered = evaluate(json.dumps(payload).encode(), reverse_attestations=True)
    assert reordered.semantic_revision_sha256 == base.semantic_revision_sha256
    assert [replace(fact, fact_id="", source_identity="") for fact in reordered.eligible_facts] == [
        replace(fact, fact_id="", source_identity="") for fact in base.eligible_facts
    ]
    assert [fact.fact_id for fact in reordered.eligible_facts] != [
        fact.fact_id for fact in base.eligible_facts
    ]
    assert reordered.audit_inventory.companyfacts != base.audit_inventory.companyfacts
