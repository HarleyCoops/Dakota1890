# Community Language Compiler Contract

This document maps the shared compiler contract across **Dakota1890** (Riggs 1890),
**Cree1865** (Watkins 1865), and **Source2Agent / volume2gym** (`docs/architecture/source-to-agent.md`),
recording **reuse vs. adapter vs. gap** before choosing any dependency.

**Dependency decision:** Keep a minimal, self-contained local contract inside `lexgym/contracts.py`
and `lexgym/policy.py` with zero runtime dependency on sibling repositories (`Cree1865` or
`volume2gym`). A public checkout of `Dakota1890` must never require a private or sibling checkout
to build, test, verify, or operate. Schema concepts remain aligned with Source2Agent's layer
boundaries so adapters can interoperate cleanly without copying private code.

## Cross-Implementation Contract Mapping

| Contract Concept | Dakota1890 (`lexgym/`) | Cree1865 (`Watkins 1865`) | Source2Agent (`volume2gym`) | Decision (Reuse / Adapter / Gap) |
|---|---|---|---|---|
| **Source spans & manifests** | `lexgym/source_manifest.py` + `riggs1890_manifest.json` (`page_id`, `section_id`, `direction`, `sha256`, `entry_id`, `source_image`) | Two-part scan (`Part I` English->Cree pp. 29–211; `Part II` Cree->English pp. 212–492/501) | Source layer: volume, revision, rights, and span citations (`source manifest`) | **Reuse** `source_manifest.py` with direction-agnostic sections (`indigenous_to_gloss`, `gloss_to_indigenous`, `comparative_table`). |
| **Citations & immutable knowledge units** | `dakota_entries.jsonl`, `english_entries.jsonl`, `edges.jsonl` preserving `headword_raw` alongside normalized `headword`/`plain` | Deduplicated entries + multi-variant clusters (`4,049` multi-variant entries) | Knowledge layer: immutable knowledge units + citations (`unit schema`) | **Adapter** via `LexicalUnit` & `SourceCitation` dataclasses in `lexgym/contracts.py`; raw transcription stays distinct from normalized, inferred, and reviewer-approved forms. |
| **Language-specific rules & packs** | `orthography.py`, `rules.py`, `POS_MAP`, `POS_CLOSED`, `PROMPTS` | Cree orthography / dialectal multi-reference grouping (`cree_answer_key`), Cree Contract anchored prompt expansion | Volume adapters (e.g. Lantern & Ledger fixture vs Railroad volume) | **Gap -> Implement** `LanguagePack` protocol in `lexgym/contracts.py` + `lexgym/packs/{riggs1890,watkins1865,comparative_table}/`. Zero language-name branches in shared core. |
| **Grouped holdout splits** | Connected-component word families (`_UnionFind` on `derived_from`, 10% bucket holdout) + `lookup_index_train.json` isolation | Family/anchor split before anchored paraphrase expansion | Holdout layer: semantic-group train/dev/test holdouts (`split manifest`) | **Reuse + Adapter**: pack supplies `family_key(unit)` and `group_edges(units)`; core partitions BEFORE variant/paraphrase generation or lookup replay. |
| **Task schemas & capabilities** | 8 task types (`gloss`, `en_to_dak`, `syllabify`, `pos`, `inflect`, `root`, `lookup_gloss`, `lookup_root_gloss`) | Bidirectional lexical QA + multi-reference targets + fluency/repair tasks | Taskset layer: canonical JSONL tasks (`ordinary`, `edge`, `conflict`, etc.) | **Reuse + Explicit N/A**: each pack declares `supported_tasks` and `unsupported_tasks` with explicit reasons (`N/A`, never `0.0`). |
| **Verifier inputs & reward ledgers** | `lexgym/scoring.py` (`score(task, completion) -> (reward, ledger)`), `SCORER_VERSIONS`, anti-hack guards | Multi-reference correctness gating (`v0.2.0`), shaping capped <= `0.25` | Verifier layer: inspectable component rubric + safety gates (`reward ledger`) | **Reuse**: deterministic verifier interface per task with versioned `scorer_version`, explicit ledger components, and zero LLM-judge requirement. |
| **Governance, policy & evidence axes** | Previously implicit (public-domain assumption) | Public-domain archive with colonial-contact framing | Rights metadata in source manifest | **Gap -> Implement** `lexgym/policy.py`: denied-by-default action matrix (`local_display`, `external_processing`, `evaluation`, `training`, `retention`, `export`, `distribution_of_weights`, `publication`) + orthogonal evidence axes (`ATTESTED`, `CORROBORATED`, `RULE-LICENSED`, `UNVERIFIED`, `COMMUNITY-APPROVED`, plus independent `RESTRICTED` access flag). |
| **Model manifests & trainer exports** | `sft_train.jsonl`, `sft_mixed.jsonl`, `rl_train.jsonl`, `TraceWriter` (`lexgym/tinker_env.py`) | SFT + Tinker GRPO configs | Trainer layer: SFT/GRPO exports + run manifest | **Adapter**: optional backend exports (local retrieval, local inference, Tinker, `verifiers`), never required for Level 0–1 offline operation. |
| **Release checks & digests** | `tools/reproduce/release_gate.py` (raw + canonical UTF-8 JSON digests, double-build determinism, zero-skip pytest) | Offline validation tests | Artifact hashes + smoke checks | **Reuse**: single shared release gate runnable on any pack's fixture or approved rebuild. |

## Shared Pipeline Stages (Language-Agnostic Core)

```mermaid
flowchart LR
  V["1. Validate (Manifest + Policy)"] --> I["2. Ingest (Raw Archival Records)"]
  I --> C["3. Cite (Immutable LexicalUnits + Evidence Axes)"]
  C --> G["4. Group (Word Families / Anchor Clusters)"]
  G --> S["5. Split (Train / Dev / Held-out Before Expansion)"]
  S --> Gen["6. Generate (Supported Tasks + Isolated Train Index)"]
  Gen --> Ver["7. Verify (Deterministic Scorer + Lineage Sidecar)"]
  Ver --> Ev["8. Evaluate (Scorecard + Explicit N/A Tasks)"]
  Ev --> Ex["9. Export (Policy-Filtered Bundle + Checksums)"]
```

## Non-Negotiable Invariants

1. **No language-name branches in shared core:** `lexgym/contracts.py`, `lexgym/policy.py`, `lexgym/source_manifest.py`, and `lexgym/lineage.py` dispatch solely through the `LanguagePack` protocol and manifest/policy schemas.
2. **Distinct text layers:** Archival transcription (`raw_headword`), normalized form (`normalized_headword`), rule-inferred candidate (`RULE-LICENSED`), and contemporary community decision (`COMMUNITY-APPROVED`) are stored in separate fields and never silently overwrite one another.
3. **Unsupported is `N/A`, not `0.0`:** A sparse one-way comparative wordlist (e.g. Tolmie & Dawson 1884) legitimately omits `en_to_dak`, `syllabify`, `inflect`, and `root` tasks and reports `N/A` with a reason.
4. **Denied-by-default policy propagation:** Policy restrictions propagate across derived graphs, retrieval indexes, SFT/RL rows, logs, exports, and model checkpoints.
