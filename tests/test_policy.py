"""Tests for Task 7: denied-by-default permission contracts and orthogonal evidence axes."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from lexgym.policy import (
    ALL_ACTIONS,
    EvidenceAxis,
    EvidenceRecord,
    PolicyDeniedError,
    PolicyEngine,
    PolicyGrant,
    PolicySet,
    propagate_restriction,
)


def _sample_policy() -> PolicySet:
    return PolicySet(
        policy_id="community-pilot-v1",
        policy_version="1.0",
        grants=[
            PolicyGrant(
                grant_id="g-local-read",
                source_id="src_a",
                record_ids=("*",),
                actions=("local_display", "evaluation"),
                purposes=("internal_review",),
                recipients=("community_reviewer",),
                expires_at="2030-01-01T00:00:00Z",
            ),
            PolicyGrant(
                grant_id="g-expired",
                source_id="src_a",
                record_ids=("*",),
                actions=("training",),
                purposes=("internal_review",),
                recipients=("community_reviewer",),
                expires_at="2020-01-01T00:00:00Z",
            ),
            PolicyGrant(
                grant_id="g-revoked",
                source_id="src_a",
                record_ids=("*",),
                actions=("export",),
                purposes=("internal_review",),
                recipients=("community_reviewer",),
                expires_at="2030-01-01T00:00:00Z",
                revoked=True,
                revocation_reason="Custodian withdrew export consent",
            ),
        ],
        denials=[
            {
                "source_id": "src_a",
                "record_ids": ["rec_sacred_001"],
                "actions": ["*"],
                "reason": "Restricted ceremonial record",
            }
        ],
    )


def test_denied_by_default_blocks_unauthorized_actions_before_write(tmp_path: Path):
    engine = PolicyEngine(_sample_policy(), now=datetime(2026, 12, 21, tzinfo=timezone.utc))
    # Authorized action passes
    engine.require(
        action="local_display",
        source_id="src_a",
        record_id="rec_001",
        purpose="internal_review",
        recipient="community_reviewer",
    )
    # Unauthorized action (external_processing, publication, etc.) raises BEFORE any write
    out_file = tmp_path / "should_not_exist.json"
    with pytest.raises(PolicyDeniedError):
        engine.require(
            action="external_processing",
            source_id="src_a",
            record_id="rec_001",
            purpose="internal_review",
            recipient="community_reviewer",
        )
        out_file.write_text("leaked", encoding="utf-8")
    assert not out_file.exists()


def test_unknown_policy_expiry_revocation_and_conservative_conflict_resolution():
    # Unknown/empty policy denies everything
    empty = PolicyEngine(None)
    for action in ALL_ACTIONS:
        decision = empty.check(
            action=action,
            source_id="public_domain_1890",
            record_id="r1",
            purpose="any",
            recipient="anyone",
        )
        assert decision.allowed is False
        assert "policy" in decision.reason.lower()

    engine = PolicyEngine(_sample_policy(), now=datetime(2026, 12, 21, tzinfo=timezone.utc))
    # Expired grant denied
    dec_exp = engine.check(
        action="training",
        source_id="src_a",
        record_id="rec_001",
        purpose="internal_review",
        recipient="community_reviewer",
    )
    assert dec_exp.allowed is False
    assert "expired" in dec_exp.reason.lower() or "no matching" in dec_exp.reason.lower()

    # Revoked grant denied
    dec_rev = engine.check(
        action="export",
        source_id="src_a",
        record_id="rec_001",
        purpose="internal_review",
        recipient="community_reviewer",
    )
    assert dec_rev.allowed is False
    assert "revoked" in dec_rev.reason.lower()

    # Conflict resolution: explicit denial overrides wildcard grant conservatively
    dec_conflict = engine.check(
        action="local_display",
        source_id="src_a",
        record_id="rec_sacred_001",
        purpose="internal_review",
        recipient="community_reviewer",
    )
    assert dec_conflict.allowed is False
    assert "restricted" in dec_conflict.reason.lower() or "denied" in dec_conflict.reason.lower()


def test_mixed_permission_batch_filters_or_blocks_conservatively():
    engine = PolicyEngine(_sample_policy(), now=datetime(2026, 12, 21, tzinfo=timezone.utc))
    batch = [
        {"source_id": "src_a", "record_id": "rec_001", "text": "allowed"},
        {"source_id": "src_a", "record_id": "rec_sacred_001", "text": "restricted"},
    ]
    # Strict batch mode fails whole batch when any item is unauthorized
    with pytest.raises(PolicyDeniedError):
        engine.require_batch(
            batch,
            action="local_display",
            purpose="internal_review",
            recipient="community_reviewer",
        )
    # Filter mode keeps only authorized items and records exclusions
    allowed_items, denied_items = engine.filter_batch(
        batch,
        action="local_display",
        purpose="internal_review",
        recipient="community_reviewer",
    )
    assert [x["record_id"] for x in allowed_items] == ["rec_001"]
    assert [x["record_id"] for x in denied_items] == ["rec_sacred_001"]


def test_evidence_axes_stay_orthogonal_and_never_promote_inference_to_attestation():
    # ATTESTED + RESTRICTED is valid: restriction is independent of evidence quality
    attested_restricted = EvidenceRecord(
        axis=EvidenceAxis.ATTESTED,
        source_spans=[{"source_id": "riggs1890", "page": 95, "entry_id": "e1"}],
        restricted=True,
    )
    assert attested_restricted.axis is EvidenceAxis.ATTESTED
    assert attested_restricted.restricted is True

    # CORROBORATED must explicitly state whether witnesses are independent or same volume
    corroborated = EvidenceRecord(
        axis=EvidenceAxis.CORROBORATED,
        source_spans=[
            {"source_id": "riggs1890", "page": 96, "entry_id": "e_dak"},
            {"source_id": "riggs1890", "page": 371, "entry_id": "e_eng"},
        ],
        corroboration_independent=False,
        corroboration_note="Both halves of Riggs 1890 volume",
    )
    assert corroborated.corroboration_independent is False

    # RULE-LICENSED must cite rule and rule_version, and cannot be promoted silently to ATTESTED
    licensed = EvidenceRecord(
        axis=EvidenceAxis.RULE_LICENSED,
        rule_id="dakota_prefix_wa",
        rule_version="v0.1",
    )
    assert licensed.axis is EvidenceAxis.RULE_LICENSED
    with pytest.raises(ValueError, match="rule_id"):
        EvidenceRecord(axis=EvidenceAxis.RULE_LICENSED)

    # Derived artifact restriction propagation: if any parent is restricted, derived output is restricted
    derived = propagate_restriction([attested_restricted, licensed])
    assert derived["restricted"] is True
    assert derived["contains_inferred"] is True
    assert derived["all_attested"] is False
