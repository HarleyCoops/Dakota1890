"""Generate publication-grade visual assets for the Dakota1890 / Cree1865 / Dawson1884
Trillium Labs post-training overview, core README, docs, and presentation.

Run from repository root:
    python scripts/build_trillium_assets.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "trillium"
OUT.mkdir(parents=True, exist_ok=True)

# Editorial palette matching cookbook/assets/* and gh-pages/cookbook/index.html
PAPER = "#FBFBF9"
PANEL = "#F1F3F0"
PANEL_ALT = "#EBF2F3"
PANEL_WARN = "#F7EFEA"
INK = "#16191C"
MUTED = "#5D656B"
RULE = "#DCDFDC"
TEAL = "#0B5A6B"
TEAL_MID = "#2F7A89"
TEAL_SOFT = "#D9E9EC"
WARN = "#9A4A12"
WARN_SOFT = "#F3DFD1"
SLATE = "#7E888F"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "axes.edgecolor": RULE,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
})


def add_box(ax, x, y, w, h, fc=PANEL, ec=RULE, lw=1.2, pad=0.008, radius=0.014):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw,
        transform=ax.transAxes, clip_on=False,
    )
    ax.add_patch(box)
    return box


def build_pipeline_diagram() -> None:
    """Visual 1: 5-stage Dictionary -> Extraction -> Dataset -> SFT -> RL + Verifier compiler."""
    fig = plt.figure(figsize=(15.6, 8.6), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    # Header
    ax.text(0.03, 0.952, "FROM ARCHIVAL DICTIONARY TO VERIFIER-BACKED POST-TRAINING",
            fontsize=9.5, fontweight="bold", color=TEAL, transform=ax.transAxes)
    ax.text(0.03, 0.906, "One compiler across historical Indigenous volumes: SFT builds lexical support; RL & executable rules shape behavior",
            fontsize=15.0, fontweight="bold", color=INK, transform=ax.transAxes)
    ax.text(0.03, 0.872, "Every stage emits auditable schemas, provenance pointers (scan page + entry_id), and deterministic checks — zero LLM-as-judge in training.",
            fontsize=9.8, color=MUTED, transform=ax.transAxes)

    stages = [
        {
            "num": "01 · SOURCE",
            "title": "Archival Volume",
            "sub": "Public-domain witnesses",
            "fc": PANEL,
            "ec": "#C5CAC8",
            "accent": INK,
            "bullets": [
                "• Riggs 1890 (Dakota)\n  665 scan pp., 2 halves +\n  62 grammar pp.",
                "• Watkins 1865 (Cree)\n  501 scan pp., Eng↔Cree\n  + loanword notes",
                "• Tolmie & Dawson 1884\n  SE BC / Ktunaxa lists\n  + georeferenced map",
            ],
            "gate": "PROVENANCE GATE\nPublic-domain scans only;\nno unconsented scraping",
        },
        {
            "num": "02 · EXTRACTION",
            "title": "VLM + Orthography",
            "sub": "Structured JSON & glyph gate",
            "fc": PANEL,
            "ec": "#C5CAC8",
            "accent": TEAL,
            "bullets": [
                "• Page-to-JSON schema:\n  headword, syllables,\n  POS, gloss, inflections",
                "• Canonical orthography:\n  maps OCR drift (4 ŋ forms,\n  é/ć, Cree macrons)",
                "• Raw string preserved\n  beside canonical form",
            ],
            "gate": "ALPHABET GATE\nOut-of-alphabet forms stay\nin graph, never enter gold",
        },
        {
            "num": "03 · DATASET",
            "title": "Graph & Task Bank",
            "sub": "Splits, anchors & tool traces",
            "fc": PANEL_ALT,
            "ec": "#9AC3CB",
            "accent": TEAL,
            "bullets": [
                "• Two-witness gold:\n  5,279 dual-attested\n  Dakota↔English forms",
                "• Word-family holdout:\n  12,135 families (10% eval,\n  zero family overlap)",
                "• Cree contract: 490k clues\n• Replayed LOOKUP: turns",
            ],
            "gate": "SPLIT & REPLAY GATE\nLookup traces must score\n1.0 in env before SFT",
        },
        {
            "num": "04 · STAGE 1 SFT",
            "title": "Mixed-Turn SFT",
            "sub": "Lexicon + tool preservation",
            "fc": TEAL_SOFT,
            "ec": TEAL,
            "accent": TEAL,
            "bullets": [
                "• LoRA r=32 on Tinker\n  (Inkling-2-Small, $33.70,\n  3 passes, 69,461 rows)",
                "• Turn-prefix-aligned\n  word + lookup rows",
                "• Recall: 3.0% → 83.5%\n• Held-out rules: 81.6%\n• Tool lookup: 100%",
            ],
            "gate": "BREAKS COLD-RL WALL\nPuts probability mass on\nunseen Indigenous tokens",
        },
        {
            "num": "05 · STAGE 2 RL",
            "title": "GRPO + Verifier Loop",
            "sub": "Policy behavior & hard rules",
            "fc": PANEL_WARN,
            "ec": "#D49B78",
            "accent": WARN,
            "bullets": [
                "• Post-SFT GRPO ($4.73\n  pilot): restores lookup\n  (0→0.85) & POS (0.38→0.73)",
                "• 8 anti-hack probes:\n  span-only, length guard,\n  no char_dice gradient",
                "• Executable morphology:\n  attested / licensed /\n  rejected (73.6% cov.)",
            ],
            "gate": "PROMOTION GATE\nLicensed ≠ gold without\nspeaker confirmation",
        },
    ]

    x0 = 0.03
    w = 0.172
    gap = 0.0195
    y_top = 0.255
    h_main = 0.575

    for i, st in enumerate(stages):
        x = x0 + i * (w + gap)
        add_box(ax, x, y_top, w, h_main, fc=st["fc"], ec=st["ec"], lw=1.4, pad=0.008, radius=0.014)

        # Stage header
        ax.text(x + 0.011, y_top + h_main - 0.036, st["num"],
                fontsize=8.0, fontweight="bold", color=st["accent"], transform=ax.transAxes)
        ax.text(x + 0.011, y_top + h_main - 0.074, st["title"],
                fontsize=11.8, fontweight="bold", color=INK, transform=ax.transAxes)
        ax.text(x + 0.011, y_top + h_main - 0.103, st["sub"],
                fontsize=8.4, color=MUTED, transform=ax.transAxes)

        ax.plot([x + 0.011, x + w - 0.011], [y_top + h_main - 0.120, y_top + h_main - 0.120],
                color=st["ec"], lw=0.9, transform=ax.transAxes)

        # Bullets with clean spacing above gate box
        cy = y_top + h_main - 0.142
        for b in st["bullets"]:
            ax.text(x + 0.011, cy, b, fontsize=8.1, color=INK, va="top", linespacing=1.28, transform=ax.transAxes)
            nlines = b.count("\n") + 1
            cy -= (0.0255 * nlines + 0.015)

        # Bottom gate box inside card (sits cleanly at y_top + 0.014 .. y_top + 0.118)
        add_box(ax, x + 0.010, y_top + 0.014, w - 0.020, 0.102,
                fc=PAPER, ec=st["ec"], lw=0.9, pad=0.004, radius=0.010)
        ax.text(x + 0.017, y_top + 0.103, st["gate"],
                fontsize=7.5, color=st["accent"], fontweight="bold", va="top", linespacing=1.28, transform=ax.transAxes)

        # Arrow to next stage
        if i < len(stages) - 1:
            ax_x1 = x + w + 0.004
            ax_x2 = x + w + gap - 0.004
            ymid = y_top + h_main * 0.54
            ax.annotate(
                "", xy=(ax_x2, ymid), xytext=(ax_x1, ymid),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.45", lw=1.6, color=TEAL),
            )

    # Bottom feedback + community handoff bar
    add_box(ax, 0.03, 0.045, 0.605, 0.155, fc=PAPER, ec=TEAL, lw=1.2, pad=0.006, radius=0.012)
    ax.text(0.045, 0.172, "CLOSED VERIFIER LOOP (IN-BOOK CEILING)", fontsize=8.4, fontweight="bold", color=TEAL, transform=ax.transAxes)
    ax.text(0.045, 0.134,
            "Rejected outputs feed negative constraints back to task generation; all-zero GRPO dead groups route to cross-entropy SFT replay\n"
            "on the same Tinker training client; full rollout traces (prompt, turns, token IDs, logprobs, per-channel reward ledger) publish to HF.",
            fontsize=8.3, color=INK, va="top", linespacing=1.35, transform=ax.transAxes)

    add_box(ax, 0.660, 0.045, 0.310, 0.155, fc=WARN_SOFT, ec=WARN, lw=1.3, pad=0.006, radius=0.012)
    ax.text(0.675, 0.172, "STAGE 6 · SPEAKER HANDOFF (LIVING LANGUAGE)", fontsize=8.4, fontweight="bold", color=WARN, transform=ax.transAxes)
    ax.text(0.675, 0.134,
            "Book-accurate ≠ contemporary speech. Open LoRA weights +\n"
            "(prompt, model attempt, narrative speaker correction) triplets\n"
            "hand off to Dakota, Cree & Ktunaxa governance (OCAP® / CARE).",
            fontsize=8.2, color=INK, va="top", linespacing=1.35, transform=ax.transAxes)

    ax.annotate(
        "", xy=(0.815, 0.208), xytext=(0.88, 0.248),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", lw=1.4, color=WARN),
    )
    ax.annotate(
        "", xy=(0.495, 0.248), xytext=(0.495, 0.208),
        xycoords="axes fraction", textcoords="axes fraction",
        arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", lw=1.4, color=TEAL, ls="--"),
    )

    fig.savefig(OUT / "pipeline_dictionary_to_rl.png", dpi=200)
    plt.close(fig)


def build_ablation_matrix() -> None:
    """Visual 2: Empirical SFT vs RL regimes + Cold-RL reward-hacking decomposition."""
    fig = plt.figure(figsize=(15.4, 6.5), dpi=200)

    fig.text(0.035, 0.945, "POST-TRAINING DIAGNOSTICS ACROSS DAKOTA (1890) AND CREE (1865)",
             fontsize=9.2, fontweight="bold", color=TEAL)
    fig.text(0.035, 0.895, "Why pure RL stalls on unseen lexicon, why naive SFT breaks tool use, and how the staged recipe fixes both",
             fontsize=14.2, fontweight="bold", color=INK)

    # Left panel: 4 regimes grouped bar chart
    ax1 = fig.add_axes([0.052, 0.16, 0.455, 0.63])
    regimes = [
        "1. Cold GRPO\nfrom Base\n(Qwen3-30B, Dakota)",
        "2. Word-Only\nSFT (3 passes)\n(Qwen3.6-35B)",
        "3. Word SFT +\n30 GRPO Steps\n(Qwen3.5-4B pilot)",
        "4. Mixed-Turn\nSFT (3 passes)\n(Inkling-2-Small)",
    ]
    recall_vals = [0.030, 0.528, 0.080, 0.835]
    rule_vals = [0.240, 0.800, 0.780, 0.816]
    lookup_vals = [0.500, 0.033, 0.850, 1.000]

    x = range(len(regimes))
    w = 0.23
    b1 = ax1.bar([i - w for i in x], recall_vals, width=w, color=TEAL, label="Lexical recall (exact / F1)")
    b2 = ax1.bar([i for i in x], rule_vals, width=w, color="#5A8F99", label="Held-out word-family rules")
    b3 = ax1.bar([i + w for i in x], lookup_vals, width=w, color=WARN, label="1-hop dictionary tool lookup")

    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.018, f"{v:.2f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=INK)

    # Clean, non-overlapping callouts placed strictly in open white space
    ax1.annotate("Exploration wall:\ncan't reinforce\nunsampled words",
                 xy=(0 - w, 0.07), xytext=(-0.42, 0.63),
                 fontsize=7.9, color=WARN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=WARN, lw=1.1, connectionstyle="arc3,rad=0.08"))
    ax1.annotate("Tool forgetting:\n0.79 → 0.03",
                 xy=(1 + w, 0.08), xytext=(1.15, 0.42),
                 fontsize=7.9, color=WARN, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=WARN, lw=1.1))
    ax1.annotate("RL restores\nLOOKUP policy",
                 xy=(2 + w, 0.89), xytext=(1.86, 0.99),
                 fontsize=7.9, color=TEAL, fontweight="bold")

    ax1.set_xticks(list(x))
    ax1.set_xticklabels(regimes, fontsize=8.5, color=INK)
    ax1.set_xlim(-0.52, 3.48)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Evaluation score on frozen splits", fontsize=9.3)
    ax1.set_title("A. Capability trade-offs across four post-training regimes", loc="left", fontsize=10.8, fontweight="bold", pad=12)
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.yaxis.grid(True, color=RULE, lw=0.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(length=0)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.3, ncol=1)

    # Right panel: Replicated Cold-RL Channel Decomposition
    ax2 = fig.add_axes([0.655, 0.16, 0.315, 0.63])
    channels = [
        "Concise length /\nformat compliance",
        "Character / diacritic\nsurface overlap",
        "Reported scalar\ncomposite reward",
        "Target containment\n(any reference)",
        "Exact lexical match\n(attested target)",
    ]
    cree_cold = [0.95, 0.42, 0.31, 0.01, 0.00]
    dakota_cold = [0.92, 0.62, 0.32, 0.06, 0.03]

    y = list(range(len(channels)))
    h = 0.34
    bars_c = ax2.barh([i + h / 2 for i in y], cree_cold, height=h, color=TEAL_MID, label="Cree 1865 cold GRPO (Qwen3-30B, 800 steps)")
    bars_d = ax2.barh([i - h / 2 for i in y], dakota_cold, height=h, color=WARN, label="Dakota 1890 cold GRPO (Qwen3-30B, 199 steps)")

    for bars in (bars_c, bars_d):
        for bar in bars:
            wval = bar.get_width()
            ax2.text(wval + 0.018, bar.get_y() + bar.get_height() / 2, f"{wval:.2f}",
                     va="center", ha="left", fontsize=8.0, color=INK, fontweight="bold")

    ax2.axvline(0.315, color=SLATE, ls="--", lw=1.0)
    ax2.text(0.34, 3.65, "Scalar climbs (~0.31)\nwhile exact match ≈ 0", fontsize=8.1, color=WARN, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(channels, fontsize=8.6, color=INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.14)
    ax2.set_xlabel("Channel score at end of cold-RL run", fontsize=9.3)
    ax2.set_title("B. Replicated RLVR Goodharting without SFT warm start", loc="left", fontsize=10.8, fontweight="bold", pad=12)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    ax2.xaxis.grid(True, color=RULE, lw=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(length=0)
    ax2.legend(frameon=False, loc="lower right", fontsize=7.8)

    fig.text(0.035, 0.03,
             "Sources: W&B runs christian-cooper-us/riggs1890-lexgym, dakota-rl-grammar (i55d4x26 / grant-clean), and thinking-machines-qwen3-30b (hda2wqhl).",
             fontsize=8.2, color=MUTED)

    fig.savefig(OUT / "sft_to_rl_ablation_matrix.png", dpi=200)
    plt.close(fig)


def build_entry_lifecycle_trace() -> None:
    """Visual 3: Concrete trace of a single dictionary word family across all 5 stages."""
    fig = plt.figure(figsize=(15.2, 5.5), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()

    ax.text(0.03, 0.93, "ANATOMY OF ONE WORD FAMILY ACROSS THE PIPELINE",
            fontsize=9.2, fontweight="bold", color=TEAL, transform=ax.transAxes)
    ax.text(0.03, 0.865, "How Riggs' printed entry for a-ska' / ska' becomes verifiable SFT turns, GRPO advantages, and rule checks",
            fontsize=14.2, fontweight="bold", color=INK, transform=ax.transAxes)

    cards = [
        (
            "1 · 1890 Scan Witness",
            PANEL, "#C5CAC8", INK,
            "Riggs (1890), Part I\nscan_page: 103 & 296\n\n"
            "a-ska', v. n.\n"
            "  to become white on.\n"
            "  [derived from ska.]\n\n"
            "ska', adj.\n"
            "  white; clear, as,\n"
            "  mini ska, clear water.",
        ),
        (
            "2 · Lexicon Graph Node",
            PANEL, "#C5CAC8", TEAL,
            "lexgym/build_graph.py\n\n"
            "entry_id: \"dak_01482\"\n"
            "headword_raw: \"a-ska'\"\n"
            "plain: \"aska\"\n"
            "syllables: [\"a\", \"ska\"]\n"
            "stress_idx: 1\n"
            "derived_from: [\"ska\"]\n"
            "family_id: \"fam_ska\"\n"
            "split: \"heldout_rule\"",
        ),
        (
            "3 · Replayed SFT Turns",
            TEAL_SOFT, TEAL, TEAL,
            "cookbook/build_mixed_sft.py\n(1 row per assistant turn)\n\n"
            "Row A → assistant:\n"
            "  LOOKUP: aska\n"
            "Obs A → env:\n"
            "  ENTRY: a-ska', v. n...\n"
            "Row B → assistant:\n"
            "  LOOKUP: ska\n"
            "Row C → assistant:\n"
            "  ANSWER: white; clear...",
        ),
        (
            "4 · GRPO Group & Ledger",
            PANEL_ALT, "#9AC3CB", TEAL,
            "lexgym/scoring.py (G=8)\n\n"
            "Rollout 1: ANSWER: white...\n"
            "  parse_ok=1, token_f1=1.00\n"
            "  entry_seen=1 → A = +0.62\n\n"
            "Rollout 4: <think>white...\n"
            "  [unclosed think block]\n"
            "  parse_ok=0, reward=0.00\n"
            "  (CoT leak blocked) → -0.38",
        ),
        (
            "5 · Morphology Checker",
            PANEL_WARN, "#D49B78", WARN,
            "lexgym/rules.py\n\n"
            "Candidate: \"awaska\"\n"
            "  alphabet_ok: True\n"
            "  rule: insert_pronoun('wa')\n"
            "  in_riggs_print: False\n\n"
            "→ Triage: LICENSED\n"
            "  (usable in Arm C;\n"
            "   never promoted to Gold\n"
            "   without Dakota speaker)",
        ),
    ]

    x0, w, gap = 0.03, 0.174, 0.0175
    y0, h = 0.09, 0.71
    for i, (title, fc, ec, col, body) in enumerate(cards):
        x = x0 + i * (w + gap)
        add_box(ax, x, y0, w, h, fc=fc, ec=ec, lw=1.3, pad=0.008, radius=0.014)
        ax.text(x + 0.012, y0 + h - 0.055, title, fontsize=10.2, fontweight="bold", color=col, transform=ax.transAxes)
        ax.plot([x + 0.012, x + w - 0.012], [y0 + h - 0.082, y0 + h - 0.082], color=ec, lw=0.9, transform=ax.transAxes)
        ax.text(x + 0.012, y0 + h - 0.115, body, fontsize=8.1, family="monospace", color=INK,
                va="top", linespacing=1.36, transform=ax.transAxes)
        if i < len(cards) - 1:
            ax.annotate(
                "", xy=(x + w + gap - 0.002, y0 + h * 0.5), xytext=(x + w + 0.002, y0 + h * 0.5),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", lw=1.5, color=TEAL),
            )

    fig.savefig(OUT / "entry_lifecycle_trace.png", dpi=200)
    plt.close(fig)


def build_three_volumes_triptych() -> None:
    """Visual 4: Archival light-table triptych of Riggs 1890 (Dakota), Watkins 1865 (Cree),
    and Tolmie & Dawson 1884 (Southeastern BC / Ktunaxa), plus standalone SE BC map crop."""
    dakota_src = Image.open(ROOT / "docs" / "collages" / "nov2026_two_parts.jpg").convert("RGB")
    dw, dh = dakota_src.size
    dakota_crop = dakota_src.crop((int(dw * 0.66), 0, dw, dh))

    cree_p1 = Image.open(ROOT / "docs" / "cree1865_source_dossier" / "screens" / "local_page_029-029.png").convert("RGB")
    cw, ch = cree_p1.size
    cree_crop = cree_p1.crop((int(cw * 0.08), int(ch * 0.10), int(cw * 0.92), int(ch * 0.62)))

    dawson_path = Path(r"C:\Users\chris\DawsonMap\FullDawsonMap.jpg")
    dawson_full = Image.open(dawson_path).convert("RGB")
    mw, mh = dawson_full.size
    se_bc_crop = dawson_full.crop((int(mw * 0.60), int(mh * 0.48), int(mw * 0.935), int(mh * 0.915)))
    se_bc_save = se_bc_crop.copy()
    se_bc_save.thumbnail((1600, 1600), Image.LANCZOS)
    se_bc_save.save(OUT / "dawson_1884_se_bc_kootenay.jpg", quality=88, optimize=True)

    cree_dash = Path(r"C:\Users\chris\Cree1865\docs\wandb_cree\cree_full_run_dashboard.png")
    if cree_dash.exists():
        shutil.copy2(cree_dash, OUT / "cree_full_run_dashboard.png")

    fig = plt.figure(figsize=(15.5, 7.0), dpi=200)
    fig.patch.set_facecolor(PAPER)

    fig.text(0.03, 0.945, "THREE HISTORICAL VOLUMES · ONE PORTABLE POST-TRAINING ARCHITECTURE",
             fontsize=9.2, fontweight="bold", color=TEAL)
    fig.text(0.03, 0.892, "Proven on Dakota (1890) and Cree (1865); extending next to Tolmie & Dawson (1884) in Southeastern BC",
             fontsize=14.5, fontweight="bold", color=INK)

    specs = [
        (
            dakota_crop,
            "VOLUME 1 · COMPLETED (SFT + RL + VERIFIER)",
            TEAL,
            "Dakota — Riggs (1890)",
            "A Dakota-English Dictionary (665 scan pp.)",
            "• 24,224 extracted entries · 12,135 word families · 1,497 rules\n"
            "• Inkling-2-Small SFT ($33.70): 3% → 83.5% recall, 100% lookup\n"
            "• Qwen3.5-4B SFT→RL ($4.73): restores lookup (0.85) & POS (0.73)\n"
            "• Executable morphology probe explains 73.6% of unseen inflections",
        ),
        (
            cree_crop,
            "VOLUME 2 · PORTED (490K ANCHORED EXPANSION + RL)",
            TEAL,
            "Cree (nēhiyawēwin) — Watkins (1865)",
            "A Dictionary of the Cree Language (501 scan pp., cihm_41985)",
            "• 463 pages → 19,560 deduped entries (4,049 multi-variant)\n"
            "• 'Cree Contract': 38,870 anchors → 490,280 varied-clue RL rows\n"
            "• Multi-reference deterministic verifier (harleycooper/cree1865)\n"
            "• Replicated cold-RL diagnostic on Qwen3-30B (800 steps, hda2wqhl)",
        ),
        (
            se_bc_crop,
            "VOLUME 3 · NEXT EXTENSION (SPARSE ISOLATE + MAP)",
            WARN,
            "Southeastern BC / Ktunaxa — Dawson (1884)",
            "Tolmie & Dawson Comparative Vocabularies + Distribution Map",
            "• Targets Ktunaxa (Kootenay, language isolate) & SE BC vocabularies\n"
            "• Stress-tests pipeline on sparse parallel field lists + dialect geography\n"
            "• Cross-volume SFT→RL recipe avoids cold-RL exploration failure\n"
            "• Designed for community-governed speaker correction (OCAP® / CARE)",
        ),
    ]

    for idx, (img, badge, col, title, sub, stats) in enumerate(specs):
        left = 0.03 + idx * 0.323
        width = 0.294

        bg_ax = fig.add_axes([left, 0.045, width, 0.80])
        bg_ax.set_axis_off()
        add_box(bg_ax, 0.0, 0.0, 1.0, 1.0, fc=PANEL if idx < 2 else PANEL_WARN,
                ec=TEAL if idx < 2 else WARN, lw=1.3, pad=0.0, radius=0.02)

        bg_ax.text(0.045, 0.945, badge, fontsize=7.8, fontweight="bold", color=col, transform=bg_ax.transAxes)
        bg_ax.text(0.045, 0.885, title, fontsize=11.8, fontweight="bold", color=INK, transform=bg_ax.transAxes)
        bg_ax.text(0.045, 0.838, sub, fontsize=8.2, color=MUTED, transform=bg_ax.transAxes)

        im_ax = fig.add_axes([left + 0.013, 0.315, width - 0.026, 0.345])
        im_fit = ImageOps.fit(img, (900, 560), method=Image.LANCZOS, centering=(0.5, 0.35))
        im_ax.imshow(im_fit)
        im_ax.set_xticks([])
        im_ax.set_yticks([])
        for sp in im_ax.spines.values():
            sp.set_edgecolor("#B8BFBD")
            sp.set_linewidth(1.0)

        bg_ax.text(0.045, 0.278, stats, fontsize=8.2, color=INK, va="top", linespacing=1.42, transform=bg_ax.transAxes)

    fig.savefig(OUT / "three_volumes_triptych.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    build_pipeline_diagram()
    build_ablation_matrix()
    build_entry_lifecycle_trace()
    build_three_volumes_triptych()
    print("Generated Trillium visual assets in:", OUT)
