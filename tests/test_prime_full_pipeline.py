"""Tests for the patched Dakota 1890 full-pipeline dataset, renderer contract, and verifiers.v1 Taskset."""
from __future__ import annotations

import asyncio
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import types

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = REPO_ROOT / "environments" / "dakota1890_full_pipeline"
PKG_DIR = ENV_ROOT / "dakota1890_full_pipeline"
DATA_DIR = PKG_DIR / "data"

for p in (REPO_ROOT, ENV_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _load_pure_scoring():
    """Load `orthography` and `scoring` directly without requiring `verifiers.v1` in minimal CPU CI."""
    pkg_stub_created = False
    if "dakota1890_full_pipeline" not in sys.modules:
        stub = types.ModuleType("dakota1890_full_pipeline")
        stub.__path__ = [str(PKG_DIR)]  # type: ignore[attr-defined]
        sys.modules["dakota1890_full_pipeline"] = stub
        pkg_stub_created = True
    try:
        orth_name = "dakota1890_full_pipeline.orthography"
        if orth_name not in sys.modules:
            orth_spec = importlib.util.spec_from_file_location(
                orth_name, PKG_DIR / "orthography.py"
            )
            assert orth_spec and orth_spec.loader
            orth_mod = importlib.util.module_from_spec(orth_spec)
            sys.modules[orth_name] = orth_mod
            orth_spec.loader.exec_module(orth_mod)

        sc_name = "dakota1890_full_pipeline.scoring"
        if sc_name not in sys.modules:
            sc_spec = importlib.util.spec_from_file_location(
                sc_name, PKG_DIR / "scoring.py"
            )
            assert sc_spec and sc_spec.loader
            sc_mod = importlib.util.module_from_spec(sc_spec)
            sys.modules[sc_name] = sc_mod
            sc_spec.loader.exec_module(sc_mod)
        return sys.modules[sc_name].score
    finally:
        if pkg_stub_created:
            del sys.modules["dakota1890_full_pipeline"]


def _import_vf1_stack():
    if sys.platform == "win32" and "fcntl" not in sys.modules:
        _fcntl = types.ModuleType("fcntl")
        _fcntl.LOCK_EX = 2  # type: ignore[attr-defined]
        _fcntl.LOCK_SH = 1  # type: ignore[attr-defined]
        _fcntl.LOCK_NB = 4  # type: ignore[attr-defined]
        _fcntl.LOCK_UN = 8  # type: ignore[attr-defined]
        _fcntl.flock = lambda *a, **kw: None  # type: ignore[attr-defined]
        _fcntl.ioctl = lambda *a, **kw: b"\x00\x00\x00\x00"  # type: ignore[attr-defined]
        sys.modules["fcntl"] = _fcntl
    if sys.platform == "win32" and "termios" not in sys.modules:
        _termios = types.ModuleType("termios")
        _termios.FIONREAD = 0x541B  # type: ignore[attr-defined]
        sys.modules["termios"] = _termios

    vf = pytest.importorskip("verifiers.v1")
    import dakota1890_full_pipeline as pkg
    from dakota1890_full_pipeline.harness import DakotaInProcessHarnessConfig
    from dakota1890_full_pipeline.runtime import (
        DakotaInProcessBackend,
        DakotaInProcessRuntimeConfig,
    )
    from dakota1890_full_pipeline.taskset import Dakota1890FullConfig
    from dakota1890_full_pipeline.toolset import DakotaLookupState

    return (
        vf,
        pkg.Dakota1890FullTaskset,
        pkg.DakotaInProcessHarness,
        DakotaInProcessHarnessConfig,
        DakotaInProcessBackend,
        DakotaInProcessRuntimeConfig,
        Dakota1890FullConfig,
        DakotaLookupState,
    )


def test_place_scorer_arms():
    score_fn = _load_pure_scoring()
    task = {
        "task": "place",
        "answer": "awabahda",
        "accepted": ["awabahda"],
        "arm": "morph_verified",
        "info": {
            "stem": "abahda",
            "insert": "wa",
            "verification_pattern": r"\A(?:waabahda|awabahda|abwahda|abawahda|abahwada|abahdawa)\Z",
        },
    }
    r_gold, led_gold = score_fn(task, "ANSWER: awabahda")
    assert r_gold == 1.0 and led_gold["exact"] == 1.0

    r_near, led_near = score_fn(task, "ANSWER: waabahda")
    assert (
        r_near == pytest.approx(0.20)
        and led_near["exact"] == 0.0
        and led_near["morph_licensed"] == 1.0
    )

    r_gated, _ = score_fn(dict(task, arm="gated"), "ANSWER: waabahda")
    assert r_gated == 0.0

    r_bad, _ = score_fn(task, "ANSWER: śuŋka")
    assert r_bad == 0.0


def test_packaged_archive_manifest_and_family_disjointness():
    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["family_overlaps"] == {
        "train_val": 0,
        "train_test": 0,
        "val_test": 0,
    }
    fams: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for sp in ("train", "val", "test"):
        for prefix in ("closed_book", "tool_lookup", "grammar"):
            arch = DATA_DIR / f"{prefix}_{sp}.jsonl.gz"
            assert arch.is_file()
            with gzip.open(arch, "rt", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    if row.get("family"):
                        fams[sp].add(row["family"])
    assert not (fams["train"] & fams["val"])
    assert not (fams["train"] & fams["test"])
    assert not (fams["val"] & fams["test"])


def test_inprocess_harness_and_runtime_plugin_resolution():
    (
        vf,
        Dakota1890FullTaskset,
        DakotaInProcessHarness,
        DakotaInProcessHarnessConfig,
        DakotaInProcessBackend,
        DakotaInProcessRuntimeConfig,
        Dakota1890FullConfig,
        DakotaLookupState,
    ) = _import_vf1_stack()
    from aiohttp import web
    from verifiers.v1.clients import ModelContext
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.runtimes.backends.custom import import_backend
    from verifiers.v1.utils.loaders import default_harness_id, harness_class

    assert default_harness_id("dakota1890_full_pipeline") == "dakota1890_full_pipeline"
    assert harness_class("dakota1890_full_pipeline") is DakotaInProcessHarness
    assert (
        import_backend("dakota1890_full_pipeline.runtime.DakotaInProcessBackend")
        is DakotaInProcessBackend
    )

    limited = list(
        Dakota1890FullTaskset(
            Dakota1890FullConfig(
                mode="closed_book", split="train", max_tasks=250, shuffle_seed=42
            )
        )
    )
    assert len(limited) == 250
    assert len({t.data.task_type for t in limited}) >= 5

    async def _exercise_inprocess_launch():
        seen_requests: list[dict] = []

        async def handle_chat(request: web.Request) -> web.Response:
            assert request.headers.get("Authorization") == "Bearer test-secret"
            body = await request.json()
            assert body.get("stream") is False
            seen_requests.append(body)
            return web.json_response(
                {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": f"ANSWER: {limited[0].data.answer}",
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 18,
                        "completion_tokens": 6,
                        "total_tokens": 24,
                    },
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handle_chat)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]

        rt_cfg = DakotaInProcessRuntimeConfig(
            import_path="dakota1890_full_pipeline.runtime.DakotaInProcessBackend"
        )
        backend = DakotaInProcessBackend(rt_cfg, name="unit")
        await backend.start()
        assert backend.workdir is None
        runtime = backend.bind()
        harness = DakotaInProcessHarness(DakotaInProcessHarnessConfig())
        trace = vf.Trace(
            task=vf.TraceTask.from_task(limited[0]),
            state=DakotaLookupState(),
            agent=vf.AgentInfo(name="agent", config=vf.AgentConfig(runtime=rt_cfg)),
        )
        ctx = ModelContext(
            client=EvalClientConfig(),
            model="Qwen/Qwen3.6-35B-A3B",
            sampling=SamplingConfig(),
        )
        res = await harness.launch(
            ctx,
            trace,
            runtime,
            f"http://127.0.0.1:{port}/v1",
            "test-secret",
            {},
            limited[0].data,
        )
        assert res.exit_code == 0
        assert len(seen_requests) == 1
        assert seen_requests[0]["messages"][0]["role"] == "system"
        assert backend.workdir is None
        await backend.stop()
        await runner.cleanup()

    asyncio.run(_exercise_inprocess_launch())


def test_taskset_modes_splits_and_disjointness():
    (
        _,
        Dakota1890FullTaskset,
        _,
        _,
        _,
        _,
        Dakota1890FullConfig,
        _,
    ) = _import_vf1_stack()
    fams: dict[str, set[str]] = {}
    for sp in ("train", "val", "test"):
        cb = list(
            Dakota1890FullTaskset(Dakota1890FullConfig(mode="closed_book", split=sp))
        )
        tl = list(
            Dakota1890FullTaskset(Dakota1890FullConfig(mode="tool_lookup", split=sp))
        )
        gr = list(Dakota1890FullTaskset(Dakota1890FullConfig(mode="grammar", split=sp)))
        assert len(cb) > 100 and len(tl) > 50 and len(gr) > 100
        assert (
            Dakota1890FullTaskset.toolsets(
                Dakota1890FullConfig(mode="closed_book", split=sp)
            )
            == []
        )
        toolsets = Dakota1890FullTaskset.toolsets(
            Dakota1890FullConfig(mode="tool_lookup", split=sp)
        )
        assert len(toolsets) == 1 and toolsets[0].server_name == ""
        fams[sp] = {t.data.family for t in cb + tl + gr if t.data.family}

    assert not (fams["train"] & fams["val"])
    assert not (fams["train"] & fams["test"])
    assert not (fams["val"] & fams["test"])

    rec = list(Dakota1890FullTaskset(Dakota1890FullConfig(mode="recall", split="test")))
    assert len(rec) >= 400


def test_taskset_model_free_validate_and_anticheat():
    (
        vf,
        Dakota1890FullTaskset,
        _,
        _,
        _,
        _,
        Dakota1890FullConfig,
        DakotaLookupState,
    ) = _import_vf1_stack()

    async def _run_checks():
        for mode, sp in (
            ("closed_book", "train"),
            ("closed_book", "val"),
            ("closed_book", "test"),
            ("grammar", "test"),
            ("recall", "test"),
            ("tool_lookup", "train"),
            ("tool_lookup", "val"),
            ("tool_lookup", "test"),
        ):
            ts = Dakota1890FullTaskset(
                Dakota1890FullConfig(mode=mode, split=sp)
            ).take(5)
            for task in ts:
                trace = vf.Trace(
                    task=vf.TraceTask.from_task(task),
                    state=DakotaLookupState(),
                    agent=vf.AgentInfo(
                        name="validator",
                        config=vf.AgentConfig(runtime=vf.SubprocessConfig()),
                        trainable=False,
                    ),
                )
                await task.setup(trace, None)
                ok = await task.validate(None, trace)
                assert (
                    ok is True
                ), f"validate() failed for mode={mode}, split={sp}, id={task.data.id}"
                assert trace.is_completed is True and trace.ok is False
                assert trace.reward == 1.0
                assert set(trace.rewards) == {
                    "dakota_reward",
                    "reward_gated",
                    "reward_baseline",
                }
                assert trace.rewards["reward_gated"].weight == 0.0
                assert trace.rewards["reward_baseline"].weight == 0.0
                assert trace.reward == pytest.approx(
                    trace.rewards["dakota_reward"].score
                )
                assert f"exact_{task.data.task_type}" in trace.metrics
                assert (
                    "reward_gated_arm" in trace.metrics
                    and "reward_baseline_arm" in trace.metrics
                )
                assert (
                    "ungated_raw_score" in trace.metrics
                    and "suspect_orthography" in trace.metrics
                )

        test_tl = next(
            iter(
                Dakota1890FullTaskset(
                    Dakota1890FullConfig(mode="tool_lookup", split="test")
                )
            )
        )
        train_toolset = Dakota1890FullTaskset.toolsets(
            Dakota1890FullConfig(mode="tool_lookup", split="train")
        )[0]
        train_toolset._inert_state.split = "train"
        obs = train_toolset.lookup_entry(test_tl.data.target_plain)
        assert obs.startswith(
            "NO ENTRY for "
        ), f"Train toolset leaked test headword {test_tl.data.target_plain}: {obs}"

    asyncio.run(_run_checks())


def test_sft_parquet_schema_leakage_and_qwen36_renderer():
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("renderers.qwen36")
    train_pq = REPO_ROOT / "data" / "prime_full_pipeline" / "train.parquet"
    val_pq = REPO_ROOT / "data" / "prime_full_pipeline" / "validation.parquet"
    summary_p = (
        REPO_ROOT / "experiments" / "prime_full_pipeline" / "corpus_summary.json"
    )
    assert summary_p.is_file()
    summary = json.loads(summary_p.read_text(encoding="utf-8"))
    assert summary["family_overlap_checks"]["train_val"] == 0
    assert summary["family_overlap_checks"]["train_test"] == 0
    assert summary["family_overlap_checks"]["val_test"] == 0
    assert (
        summary["family_overlap_checks"]["exclusive_heldout_surface_leaks_in_train"]
        == 0
    )

    if os.environ.get("OFFLINE") == "1" or not (train_pq.is_file() and val_pq.is_file()):
        pytest.skip("Local parquet / online HF tokenizer check skipped in OFFLINE CI")

    train_tbl = pq.read_table(train_pq)
    val_tbl = pq.read_table(val_pq)
    assert train_tbl.num_rows > 80000
    assert val_tbl.num_rows > 2000
    assert set(train_tbl.column_names) >= {
        "messages",
        "tools",
        "source",
        "task",
        "split",
    }

    sample_rows = train_tbl.slice(0, 300).to_pylist()
    mcp_rows = [r for r in sample_rows if r["source"].startswith("mcp_tool_")]
    cb_rows = [r for r in sample_rows if r["tools"] == "[]"]
    assert mcp_rows and cb_rows

    from renderers.configs import Qwen36RendererConfig
    from renderers.qwen36 import Qwen36Renderer
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.6-35B-A3B")
    renderer = Qwen36Renderer(tok, Qwen36RendererConfig(enable_thinking=False))

    for row in [mcp_rows[0], cb_rows[0]]:
        tools = json.loads(row["tools"]) if row["tools"] else []
        clean_msgs = []
        for m in row["messages"]:
            cm = {k: v for k, v in m.items() if v is not None}
            if "tool_calls" in cm:
                for tc in cm["tool_calls"]:
                    tc["function"]["arguments"] = json.loads(
                        tc["function"]["arguments"]
                    )
            clean_msgs.append(cm)
        rendered = renderer.render(clean_msgs, tools=tools or None)
        assert len(rendered.token_ids) == len(rendered.sampled_mask)
        assert any(
            rendered.sampled_mask
        ), "Expected trainable assistant tokens in sampled_mask"
        decoded = tok.decode(rendered.token_ids)
        assert "<think>\n\n</think>\n\n" in decoded
        if tools:
            assert "<tool_call>\n<function=lookup_entry>" in decoded
            assert "<tool_response>" in decoded
