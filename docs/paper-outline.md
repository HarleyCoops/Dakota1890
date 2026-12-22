# Paper Outline — Community Language Compiler

**Working Title:** *From Dictionaries to Verifiable Learning Environments: A Reproducible Post-Training Pipeline for Low-Resource Languages*

**Core Research Question:** What can an organization independently construct, verify, change,
and maintain from a limited historical collection without a large modern corpus?

## Sections (Separating Measured Results, Historical Reports, Proposed Work & Open Questions)

1. **Introduction & Framing:** Position the *method* as reusable community infrastructure,
   never an archival model as contemporary linguistic authority. Explicitly treat Level 0
   (cited searchable dictionary) and Level 1 (grounded retrieval + abstention) as complete,
   valid products — training, cloud processing, and publication are independent choices.
2. **Trusted Source Manifests & Reproducible Graph Compilation:**
   - Case study of the silent incomplete-checkout failure (239 vs 336 pages) and how
     independently checked manifests + atomic staging promotion eliminate silent partial builds.
   - Separating fixture checks, pinned dataset replay, source rebuild, and scan-to-text OCR provenance.
3. **Family-Aware Splits, Lineage Sidecars, and Tool-Observation Isolation:**
   - Connected-component word-family holdouts, raw-glyph preservation, normalization collision
     audits, two-hop lineage traces, and isolating training-time tool indexes (`lookup_index_train.json`)
     from open-book evaluation (`lookup_index.json`).
4. **Mixed-Trajectory SFT & Verifier-Backed GRPO (Historical Evidence & Experiment 1 Protocol):**
   - Historical single-seed observations: cold RL Goodharting partial credit, word-only SFT
     erasing tool use, mixed-trajectory SFT preserving 100% 1-hop/2-hop lookup while lifting
     recall (`3.0% -> 83.5%`), and post-SFT GRPO recovering tool behavior (`0.00 -> 0.85`).
   - Preregistered multi-seed Experiment 1 protocol (Arms A–G + matched-compute control,
     10,000 paired family-cluster bootstrap resamples).
5. **Executable Linguistic Verifiers & Orthogonal Evidence Axes:**
   - Distinguishing `ATTESTED`, `CORROBORATED` (same-volume vs independent), `RULE-LICENSED`,
     `UNVERIFIED`, and `COMMUNITY-APPROVED` independently of `RESTRICTED` access policy.
6. **Cross-Pack Transfer & Scarcity Curves (Experiments 2 & 3):**
   - CPU-only nested family-prefix yields (`100` to `15,363` training entries) and cross-pack
     format transfer across Riggs (1890), Watkins (1865), and Tolmie & Dawson (1884) sparse tables
     with explicit `N/A` reporting.
7. **Community-Controlled Review, Withdrawal & Independent Handoff (Experiments 4 & 5):**
   - Non-consensus review history, explicit per-channel downstream opt-in, do-not-retain guarantees,
     withdrawal tombstones, checkpoint dependency quarantine, and the independent operator handoff protocol.
8. **Limitations, Costs & Governance Boundaries:** Negative results, monetary & human review costs,
   contemporary authority limits, and OCAP®/CARE framing as conversation inputs rather than substitutes
   for explicit community agreements.
