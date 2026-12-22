"""Denied-by-default permission contracts and orthogonal evidence axes.

Governance principles enforced here:
  - Actions are denied by default unless matched by an active, non-expired,
    non-revoked grant scoped to source, record, purpose, recipient, and policy version.
  - Conflicts resolve conservatively: any matching explicit denial overrides any grant.
  - Public-domain status or model confidence NEVER implies permission.
  - Restrictions propagate conservatively into derived artifacts, retrieval indexes,
    logs, backups, evaluation reports, exports, and model checkpoints.
  - Evidence axes are strictly orthogonal to access restrictions (`restricted: bool`).
    An inferred (`RULE-LICENSED`) candidate is never silently promoted to `ATTESTED`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable

ALL_ACTIONS: tuple[str, ...] = (
    "local_display",
    "external_processing",
    "evaluation",
    "training",
    "retention",
    "export",
    "distribution_of_weights",
    "publication",
)


class PolicyDeniedError(PermissionError):
    """Raised before any external call, export, or write when policy denies an action."""

    def __init__(self, decision: "PolicyDecision") -> None:
        super().__init__(
            f"Policy denied action={decision.action!r} source={decision.source_id!r} "
            f"record={decision.record_id!r} purpose={decision.purpose!r} "
            f"recipient={decision.recipient!r}: {decision.reason}"
        )
        self.decision = decision


class EvidenceAxis(str, Enum):
    ATTESTED = "ATTESTED"
    CORROBORATED = "CORROBORATED"
    RULE_LICENSED = "RULE-LICENSED"
    UNVERIFIED = "UNVERIFIED"
    COMMUNITY_APPROVED = "COMMUNITY-APPROVED"


@dataclass(frozen=True)
class EvidenceRecord:
    """Orthogonal evidence metadata plus independent access restriction flag."""

    axis: EvidenceAxis
    source_spans: list[dict[str, Any]] = field(default_factory=list)
    corroboration_independent: bool | None = None
    corroboration_note: str | None = None
    rule_id: str | None = None
    rule_version: str | None = None
    review_authority: str | None = None
    review_scope: str | None = None
    restricted: bool = False

    def __post_init__(self) -> None:
        if self.axis is EvidenceAxis.RULE_LICENSED:
            if not self.rule_id or not self.rule_version:
                raise ValueError("RULE-LICENSED evidence must cite both rule_id and rule_version")
        if self.axis is EvidenceAxis.CORROBORATED:
            if self.corroboration_independent is None:
                raise ValueError(
                    "CORROBORATED evidence must explicitly state corroboration_independent (True or False)"
                )
        if self.axis is EvidenceAxis.COMMUNITY_APPROVED:
            if not self.review_authority or not self.review_scope:
                raise ValueError(
                    "COMMUNITY-APPROVED evidence must record review_authority and review_scope separately"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis.value,
            "source_spans": self.source_spans,
            "corroboration_independent": self.corroboration_independent,
            "corroboration_note": self.corroboration_note,
            "rule_id": self.rule_id,
            "rule_version": self.rule_version,
            "review_authority": self.review_authority,
            "review_scope": self.review_scope,
            "restricted": self.restricted,
        }


def propagate_restriction(records: Iterable[EvidenceRecord]) -> dict[str, Any]:
    """Conservatively propagate restrictions and evidence lineage into a derived artifact."""
    recs = list(records)
    return {
        "restricted": any(r.restricted for r in recs),
        "contains_inferred": any(r.axis in (EvidenceAxis.RULE_LICENSED, EvidenceAxis.UNVERIFIED) for r in recs),
        "all_attested": bool(recs) and all(
            r.axis in (EvidenceAxis.ATTESTED, EvidenceAxis.CORROBORATED) for r in recs
        ),
        "axes_present": sorted({r.axis.value for r in recs}),
    }


def _parse_iso(ts: str) -> datetime:
    text = ts.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _matches_scope(value: str, allowed: Iterable[str]) -> bool:
    allowed_set = set(allowed)
    return "*" in allowed_set or value in allowed_set


@dataclass(frozen=True)
class PolicyGrant:
    grant_id: str
    source_id: str
    record_ids: tuple[str, ...]
    actions: tuple[str, ...]
    purposes: tuple[str, ...]
    recipients: tuple[str, ...]
    expires_at: str
    revoked: bool = False
    revocation_reason: str | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicyGrant":
        return cls(
            grant_id=str(data["grant_id"]),
            source_id=str(data["source_id"]),
            record_ids=tuple(data.get("record_ids") or ()),
            actions=tuple(data.get("actions") or ()),
            purposes=tuple(data.get("purposes") or ()),
            recipients=tuple(data.get("recipients") or ()),
            expires_at=str(data["expires_at"]),
            revoked=bool(data.get("revoked", False)),
            revocation_reason=data.get("revocation_reason"),
        )


@dataclass(frozen=True)
class PolicySet:
    policy_id: str
    policy_version: str
    grants: list[PolicyGrant] = field(default_factory=list)
    denials: list[dict[str, Any]] = field(default_factory=list)
    fixture_only: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicySet":
        if not isinstance(data, dict) or not data.get("policy_id") or not data.get("policy_version"):
            raise ValueError("PolicySet requires 'policy_id' and 'policy_version'")
        grants = [PolicyGrant.from_dict(g) for g in data.get("grants", [])]
        return cls(
            policy_id=str(data["policy_id"]),
            policy_version=str(data["policy_version"]),
            grants=grants,
            denials=list(data.get("denials") or []),
            fixture_only=bool(data.get("fixture_only", False)),
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "PolicySet":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    action: str
    source_id: str
    record_id: str
    purpose: str
    recipient: str
    policy_id: str | None
    policy_version: str | None
    reason: str
    matched_grant_id: str | None = None


class PolicyEngine:
    """Denied-by-default policy evaluator."""

    def __init__(self, policy: PolicySet | None, *, now: datetime | None = None) -> None:
        self.policy = policy
        self._now = now

    def _current_time(self) -> datetime:
        return self._now if self._now is not None else datetime.now(timezone.utc)

    def check(
        self,
        *,
        action: str,
        source_id: str,
        record_id: str,
        purpose: str,
        recipient: str,
    ) -> PolicyDecision:
        if action not in ALL_ACTIONS:
            return PolicyDecision(
                allowed=False,
                action=action,
                source_id=source_id,
                record_id=record_id,
                purpose=purpose,
                recipient=recipient,
                policy_id=self.policy.policy_id if self.policy else None,
                policy_version=self.policy.policy_version if self.policy else None,
                reason=f"Unknown policy action {action!r}; denied by default",
            )

        if self.policy is None:
            return PolicyDecision(
                allowed=False,
                action=action,
                source_id=source_id,
                record_id=record_id,
                purpose=purpose,
                recipient=recipient,
                policy_id=None,
                policy_version=None,
                reason="No policy loaded; all actions denied by default",
            )

        # 1. Explicit denials always win (conservative conflict resolution)
        for denial in self.policy.denials:
            d_src = denial.get("source_id", "*")
            d_recs = denial.get("record_ids", ["*"])
            d_acts = denial.get("actions", ["*"])
            if (
                (d_src == "*" or d_src == source_id)
                and _matches_scope(record_id, d_recs)
                and _matches_scope(action, d_acts)
            ):
                return PolicyDecision(
                    allowed=False,
                    action=action,
                    source_id=source_id,
                    record_id=record_id,
                    purpose=purpose,
                    recipient=recipient,
                    policy_id=self.policy.policy_id,
                    policy_version=self.policy.policy_version,
                    reason=f"Explicit denial: {denial.get('reason', 'restricted record')}",
                )

        # 2. Search for an active, unexpired, unrevoked matching grant
        now = self._current_time()
        saw_revoked: str | None = None
        saw_expired: str | None = None

        for grant in self.policy.grants:
            if grant.source_id not in ("*", source_id):
                continue
            if not _matches_scope(record_id, grant.record_ids):
                continue
            if not _matches_scope(action, grant.actions):
                continue
            if not _matches_scope(purpose, grant.purposes):
                continue
            if not _matches_scope(recipient, grant.recipients):
                continue
            if grant.revoked:
                saw_revoked = grant.revocation_reason or f"Grant {grant.grant_id} was revoked"
                continue
            if _parse_iso(grant.expires_at) <= now:
                saw_expired = f"Grant {grant.grant_id} expired at {grant.expires_at}"
                continue
            return PolicyDecision(
                allowed=True,
                action=action,
                source_id=source_id,
                record_id=record_id,
                purpose=purpose,
                recipient=recipient,
                policy_id=self.policy.policy_id,
                policy_version=self.policy.policy_version,
                reason=f"Authorized by grant {grant.grant_id}",
                matched_grant_id=grant.grant_id,
            )

        if saw_revoked:
            reason = f"Revoked: {saw_revoked}"
        elif saw_expired:
            reason = f"Expired: {saw_expired}"
        else:
            reason = "No matching active grant; denied by default"

        return PolicyDecision(
            allowed=False,
            action=action,
            source_id=source_id,
            record_id=record_id,
            purpose=purpose,
            recipient=recipient,
            policy_id=self.policy.policy_id,
            policy_version=self.policy.policy_version,
            reason=reason,
        )

    def require(
        self,
        *,
        action: str,
        source_id: str,
        record_id: str,
        purpose: str,
        recipient: str,
    ) -> PolicyDecision:
        decision = self.check(
            action=action,
            source_id=source_id,
            record_id=record_id,
            purpose=purpose,
            recipient=recipient,
        )
        if not decision.allowed:
            raise PolicyDeniedError(decision)
        return decision

    def require_batch(
        self,
        records: Iterable[dict[str, Any]],
        *,
        action: str,
        purpose: str,
        recipient: str,
    ) -> list[PolicyDecision]:
        decisions = []
        for rec in records:
            decisions.append(
                self.require(
                    action=action,
                    source_id=str(rec.get("source_id", "")),
                    record_id=str(rec.get("record_id", rec.get("entry_id", ""))),
                    purpose=purpose,
                    recipient=recipient,
                )
            )
        return decisions

    def filter_batch(
        self,
        records: Iterable[dict[str, Any]],
        *,
        action: str,
        purpose: str,
        recipient: str,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        allowed_items: list[dict[str, Any]] = []
        denied_items: list[dict[str, Any]] = []
        for rec in records:
            dec = self.check(
                action=action,
                source_id=str(rec.get("source_id", "")),
                record_id=str(rec.get("record_id", rec.get("entry_id", ""))),
                purpose=purpose,
                recipient=recipient,
            )
            if dec.allowed:
                allowed_items.append(rec)
            else:
                denied_items.append({**rec, "_policy_denial_reason": dec.reason})
        return allowed_items, denied_items
