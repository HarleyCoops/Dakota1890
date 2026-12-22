# Offline Operator & Reviewer Guide — Dakota 1890 Baseline

This guide allows any operator or non-programmer reviewer to install, run, search,
inspect citations, run 1890s baseline inference, record corrections, restrict or
withdraw entries, and export/restore verified bundles on an offline machine — with
**zero cloud accounts, zero API keys, and zero developer assistance**.

## Important Authority & Attribution Boundary

- All baseline entries come from **Stephen R. Riggs, *A Dakota-English Dictionary* (1890)**.
- Historical evidence is **not** a statement about contemporary usage, and a dictionary
  is **not** a fluent speaker.
- When the 1890 baseline abstains because a word is not found in Riggs (1890), that means
  absence from the 1890 book — **not** absence from living Dakota.
- Contemporary communities choose their own governance, reviewers, retention, permitted
  uses, and right to stop. A decision not to train, share, or deploy a model is valid.

## 1. Quick Start (Offline CPU, 2 Minutes)

Prerequisites: Python 3.12+ (only standard library is needed to run the server; `pytest`
from `requirements-cpu.txt` is needed to run verification tests).

```bash
# Optional: install offline test runner
pip install -r requirements-cpu.txt

# Verify the offline pipeline on the packaged rights-cleared fixture
python -m tools.reproduce fixture --work-dir lexgym_runs/reproduce_fixture
```

### Launch the Local 1890s Baseline Model & Reviewer Web UI

Against the full local 336-page Riggs 1890 graph (`data/lexicon_graph`, 24,224 entries):

```bash
python -m reviewer --graph-dir data/lexicon_graph --state-dir lexgym_runs/review_state --port 8765
```

Or against the packaged offline fixture (no external extraction needed):

```bash
python -m reviewer --graph-dir lexgym_runs/reproduce_fixture/lexicon_graph --state-dir lexgym_runs/fixture_review_state --port 8765
```

Open **http://127.0.0.1:8765** in any local web browser.

### Optional: Connect a Live Neural Inference Endpoint (Local or Hosted)

The UI defaults to the **offline Level 1 Riggs (1890) Grounded Baseline** (deterministic
lookup + 2-hop traversal + executable morphology checker + abstention). To also compare
a fine-tuned neural model side-by-side against Riggs (1890), pass any OpenAI-compatible
endpoint (such as a local Ollama / `llama-server` / vLLM instance or an authorized Tinker
endpoint):

```bash
# Example with a local llama.cpp / Ollama OpenAI-compatible server:
python -m reviewer \
  --graph-dir data/lexicon_graph \
  --endpoint-url http://127.0.0.1:11434/v1 \
  --model-id qwen3.5:4b \
  --port 8765
```

Then check **Query live OpenAI-compatible / Tinker model** in the web interface. Every live
model output is automatically displayed alongside the Riggs (1890) archival citation and
deterministic verifier score.

## 2. Non-Programmer Reviewer Workflow (Browser Only)

1. **Search:** Type a Dakota word (use the on-screen diacritic keypad for `ć ġ ḣ ŋ ś ź ṭ ḳ ṗ '`) or English gloss in Section 3 and click **Search**.
2. **Inspect:** Click any result to view the raw 1890 transcription beside the normalized form, inflected forms, derivation root, scan page number, source image filename, and existing review history.
3. **Review (No Forced Consensus):** Choose an action (`accept`, `correct`, `add_variant`, `mark_historical`, `restrict`, `reject`, `defer`, `explain`). Conflicting reviews from different reviewers are preserved side by side.
4. **Explicit Permissions:** Choose downstream checkboxes individually (`Local display`, `Evaluation`, `Training`, `Export`). **Training is unchecked by default** so corrections never silently enter model training.
5. **Do-Not-Retain Protection:** Leave **Retain narrative text** unchecked if a note should not be written to disk.
6. **Withdraw:** Click **Withdraw Entry (Tombstone)** to remove an entry from search, indexes, and future exports, block it from re-entering via older exports, and quarantine any registered checkpoints that depended on it.
   - *Honesty note:* Deleting a row does not erase already-learned neural weights; quarantined checkpoints must be replaced by retraining from eligible inputs if removal from weights is required.
7. **Export Permitted Subset:** Enter an export name in Section 5 and click **Export Permitted Bundle**. Restricted and withdrawn entries are excluded automatically and SHA-256 checksums are generated.

## 3. Packaging, Backup, Restore & Rollback (Levels 0–4)

Export any selectable capability level (`0` = dictionary only, `1` = retrieval + abstention,
`2` = SFT export, `3` = GRPO + evals, `4` = community review ledger):

```bash
# Export Level 1 offline retrieval bundle
python -m tools.reproduce.package_bundle export \
  --level 1 \
  --graph-dir data/lexicon_graph \
  --task-dir data/lexgym_tasks \
  --out lexgym_runs/bundle_level1

# Verify SHA-256 checksums and restore onto a clean second machine
python -m tools.reproduce.package_bundle restore \
  --bundle lexgym_runs/bundle_level1 \
  --dest /path/to/clean_machine/dakota1890
```

**Rollback:** Keep prior dated bundles untouched. To roll back, restore the previous verified
bundle directory and restart `python -m reviewer --graph-dir <PREVIOUS_RESTORE_DIR>`.

## 4. Permission & Maintenance Checklist Template

Before ingesting any new community source, record in `policy.json`:

- **Source ID & Edition:** exact title, compiler, year, and variety attribution
- **Custodian & Review Roles:** named roles authorized to approve, restrict, or withdraw
- **Action Grants (Denied by Default):** separate yes/no per action (`local_display`,
  `external_processing`, `evaluation`, `training`, `retention`, `export`,
  `distribution_of_weights`, `publication`)
- **Purpose, Recipient, Expiry & Policy Version:** explicit ISO-8601 expiration timestamp
- **Withdrawal Procedure:** who can issue a withdrawal tombstone and which checkpoints depend on the source
