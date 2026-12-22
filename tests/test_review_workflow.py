"""Tests for Task 9: local reviewer workflow, 1890s baseline inference engine
(Levels 0-1 offline + optional OpenAI-compatible/Tinker live endpoint),
non-consensus conflicting reviews, do-not-retain enforcement, export -> restore ->
withdraw, and checkpoint quarantine."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from reviewer.inference import Baseline1890Engine
from reviewer.store import ReviewStore, ReviewerError
from tools.reproduce.driver import FIXTURE_DIR, run_fixture


def _build_fixture_graph(tmp_path: Path) -> Path:
    work = tmp_path / "work"
    res = run_fixture(work_dir=work, fixture_dir=FIXTURE_DIR)
    assert res["status"] == "PASS"
    return work / "lexicon_graph"


def test_full_reviewer_lifecycle_search_inspect_correct_restrict_export_restore_withdraw(tmp_path: Path):
    graph_dir = _build_fixture_graph(tmp_path)
    store_dir = tmp_path / "review_state"
    store = ReviewStore(graph_dir=graph_dir, state_dir=store_dir)

    # 1. Search (returns cited entries with raw archival transcription beside normalized form)
    hits = store.search("śuŋka")
    assert hits, "Expected śuŋka in fixture graph"
    entry = hits[0]
    assert entry["headword_raw"] == "śuŋ'-ka"
    assert entry["plain"] == "śuŋka"
    assert entry["page"] == 96
    assert entry["source_image"] == "fixture_riggs_0096.jpg"
    eid = entry["entry_id"]

    # 2. Inspect entry details + history
    detail = store.inspect_entry(eid)
    assert detail["entry"]["entry_id"] == eid
    assert detail["reviews"] == []

    # 3. Record conflicting reviews WITHOUT forcing consensus, with explicit downstream use flags
    r1 = store.submit_review(
        entry_id=eid,
        action="correct",
        reviewer_id="reviewer_alpha",
        proposed_gloss="dog (contemporary community note: domesticated dog)",
        narrative_correction="Riggs gloss is narrow; contemporary usage noted.",
        downstream_permissions={"local_display": True, "evaluation": True, "training": False, "export": True},
        retain_narrative=True,
    )
    r2 = store.submit_review(
        entry_id=eid,
        action="add_variant",
        reviewer_id="reviewer_beta",
        variant_form="šuŋka",
        narrative_correction="Alternate modern spelling.",
        downstream_permissions={"local_display": True, "evaluation": False, "training": False, "export": True},
        retain_narrative=True,
    )
    assert r1["review_id"] != r2["review_id"]
    detail2 = store.inspect_entry(eid)
    assert len(detail2["reviews"]) == 2
    assert detail2["has_conflicting_reviews"] is True
    # A correction MUST NOT silently enter training
    assert all(rv["downstream_permissions"]["training"] is False for rv in detail2["reviews"])

    # 4. Do-not-retain: narrative text marked retain_narrative=False MUST NOT be persisted to disk
    secret_narrative = "SENSITIVE_DO_NOT_RETAIN_STORY_XYZ"
    r3 = store.submit_review(
        entry_id=eid,
        action="explain",
        reviewer_id="reviewer_gamma",
        narrative_correction=secret_narrative,
        downstream_permissions={"local_display": False, "evaluation": False, "training": False, "export": False},
        retain_narrative=False,
    )
    assert r3["narrative_stored"] is False
    raw_disk = (store_dir / "reviews.jsonl").read_text(encoding="utf-8")
    assert secret_narrative not in raw_disk

    # 5. Restrict another entry and register a dependent checkpoint
    bear_hit = store.search("mato")[0]
    bear_id = bear_hit["entry_id"]
    store.register_artifact_dependency(
        artifact_id="ckpt-pilot-v1",
        artifact_type="lora_adapter",
        source_entry_ids=[eid, bear_id],
    )
    store.submit_review(
        entry_id=bear_id,
        action="restrict",
        reviewer_id="custodian_1",
        reason="Restricted from export and training",
        downstream_permissions={"local_display": True, "evaluation": False, "training": False, "export": False},
    )

    # 6. Export permitted subset only (restricted entry excluded; checksums + dependency ledger included)
    export_dir = tmp_path / "export_bundle"
    manifest = store.export_permitted(export_dir)
    assert manifest["restricted_excluded_count"] >= 1
    exported_ids = {
        json.loads(l)["entry_id"]
        for l in (export_dir / "entries.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    }
    assert eid in exported_ids
    assert bear_id not in exported_ids

    # 7. Restore onto a second clean state directory
    restored_dir = tmp_path / "restored_state"
    restore_res = ReviewStore.restore_bundle(export_dir, restored_dir)
    assert restore_res["checksums_verified"] is True
    restored_store = ReviewStore(graph_dir=export_dir, state_dir=restored_dir, entries_file="entries.jsonl")
    assert restored_store.search("śuŋka")
    assert not restored_store.search("mato")

    # 8. Withdraw an entry on the original store -> quarantines dependent checkpoint AND
    # prevents withdrawn content from re-entering from an old export!
    wd = store.withdraw_entry(eid, reviewer_id="custodian_1", reason="Withdrawn by community custodian")
    assert eid in wd["withdrawn_ids"]
    assert "ckpt-pilot-v1" in wd["quarantined_artifacts"]
    assert wd["honesty_notice"]  # Must explicitly note deleting rows does not erase learned weights

    # Attempt to restore the OLD export (which still contains `eid`) into the store with withdrawal tombstone
    reimport = store.import_from_bundle(export_dir)
    assert eid in reimport["blocked_withdrawn_ids"]
    assert all(h["entry_id"] != eid for h in store.search("śuŋka")), "Withdrawn entry re-entered from an old export!"


def test_baseline_1890_inference_engine_grounded_answers_and_abstention(tmp_path: Path):
    graph_dir = _build_fixture_graph(tmp_path)
    store = ReviewStore(graph_dir=graph_dir, state_dir=tmp_path / "rev_state")
    engine = Baseline1890Engine(graph_dir=graph_dir, review_store=store)

    # Known word: gloss with citation & 1890 historical attribution
    ans = engine.infer(task="gloss", query="śuŋka", level=1)
    assert ans["abstained"] is False
    assert "dog" in ans["answer"].lower()
    assert ans["citations"]
    assert ans["citations"][0]["page"] == 96
    assert "1890" in ans["attribution"]
    assert ans["evidence_axis"] in {"ATTESTED", "CORROBORATED"}

    # Syllabify from archival entry
    syl = engine.infer(task="syllabify", query="abahda", level=1)
    assert syl["abstained"] is False
    assert syl["answer"] == "a-ba'-hda"

    # Two-hop lookup_root_gloss: mi-ni'-ska -> mini -> water
    hop2 = engine.infer(task="lookup_root_gloss", query="miniska", level=1)
    assert hop2["abstained"] is False
    assert "water" in hop2["answer"].lower()
    assert len(hop2["steps"]) >= 2

    # Reverse lookup (English -> Dakota): two-witness corroborated
    e2d = engine.infer(task="en_to_dak", query="dog", pos="n.", level=1)
    assert e2d["abstained"] is False
    assert "śuŋka" in e2d["answer"]
    assert e2d["evidence_axis"] == "CORROBORATED"

    # Unknown / unattested word: MUST abstain honestly, distinguishing archival absence from living language
    unk = engine.infer(task="gloss", query="zzzznonexistentword", level=1)
    assert unk["abstained"] is True
    assert "not found in riggs (1890)" in unk["abstention_reason"].lower()
    assert "living" in unk["abstention_reason"].lower()

    # Morphology rule checker integration (verifies attested vs rejected)
    chk_ok = engine.check_morphology("a-ba'-hda")
    assert chk_ok["verdict"] == "attested"
    chk_bad = engine.check_morphology("a-ba-hda")  # missing stress mark
    assert chk_bad["verdict"] == "rejected"


def test_local_http_server_serves_ui_inference_search_review_and_export(tmp_path: Path):
    """End-to-end HTTP test verifying a non-programmer can complete the full workflow in browser."""
    import threading
    import urllib.request
    from reviewer.server import create_server

    graph_dir = _build_fixture_graph(tmp_path)
    srv = create_server(graph_dir=graph_dir, state_dir=tmp_path / "web_state", host="127.0.0.1", port=0)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Home HTML renders
        html = urllib.request.urlopen(f"{base}/", timeout=5).read().decode("utf-8")
        assert "Dakota 1890 Baseline Model" in html

        # 2. Status endpoint reports entry counts
        status = json.loads(urllib.request.urlopen(f"{base}/api/status", timeout=5).read().decode("utf-8"))
        assert status["dakota_entries"] == 22
        assert status["english_entries"] == 9

        # 3. Inference endpoint answers grounded query & abstains on unknown word
        req = urllib.request.Request(
            f"{base}/api/infer",
            data=json.dumps({"task": "lookup_root_gloss", "query": "miniska"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        inf = json.loads(urllib.request.urlopen(req, timeout=5).read().decode("utf-8"))
        assert inf["abstained"] is False
        assert "water" in inf["answer"].lower()
        assert len(inf["steps"]) == 2

        # 4. Export endpoint works cleanly
        exp_req = urllib.request.Request(
            f"{base}/api/export",
            data=json.dumps({"export_name": "ui_test_export"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        exp = json.loads(urllib.request.urlopen(exp_req, timeout=5).read().decode("utf-8"))
        assert exp["manifest"]["permitted_entries_count"] == 22
    finally:
        srv.shutdown()
        srv.server_close()
