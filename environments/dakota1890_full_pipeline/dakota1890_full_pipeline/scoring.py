"""Deterministic verifiers for the Dakota 1890 full pipeline.

Covers all eight Riggs 1890 LexGym task types (`syllabify`, `pos`, `inflect`,
`root`, `en_to_dak`, `gloss`, `lookup_gloss`, `lookup_root_gloss`) with the
exact LexGym reward composition and arms (`baseline`, `gated`, `morph_verified`),
plus `place` (Riggs Grammar sections 48/55 pronoun marker insertion for
`wa`, `ya`, `ma`, `ni`).
"""
from __future__ import annotations

import re

from .orthography import canon, is_suspect, loose, plain

_THINK = re.compile(r"<think>.*?</think>", re.S)
_STOP = set("a an the to of as or and in on for with by be is it one any which that at from".split())
MAX_SPAN_RATIO = 3.0

# Frozen train-only admitted morphological edits (min_count >= 25 on Riggs 1890 training families only).
# Used ONLY when task["arm"] == "morph_verified" (Experiment 1 Arm G); never promotes licensed forms to gold.
_FROZEN_TRAIN_MORPH_EDITS: frozenset[tuple[str, str]] = frozenset({
    ("", "wa"), ("", "ma"), ("", "ya"), ("", "m"), ("", "ni"), ("", "mi"), ("", "uŋ"), ("", "un"),
    ("y", "md"), ("ki", "we"), ("y", "d"), ("k", "m"), ("ya", "mayan"), ("ki", "ye"),
})
_INFLECT_STEM_RE = re.compile(r"Dakota word:\s*([^\s(]+)")

SCORER_VERSIONS = {
    "baseline": "2026-11-10.2",
    "gated": "2026-11-13-gated.1",
    "morph_verified": "2026-12-29-full-pipeline.1",
}
SCORER_VERSION = SCORER_VERSIONS["baseline"]


def scorer_version(arm: str = "baseline") -> str:
    """The scorer version in force for a reward arm."""
    return SCORER_VERSIONS.get(arm, SCORER_VERSIONS["baseline"])


def extract_answer(text: str) -> tuple[str, bool]:
    """Return (answer span, parse_ok)."""
    t = _THINK.sub("", text or "")
    if "</think>" in t:
        t = t.split("</think>")[-1]
    t = t.split("<think>")[0].strip()
    m = list(re.finditer(r"ANSWER\s*:", t, flags=re.I))
    if m:
        rest = t[m[-1].end():].strip()
        span = rest.splitlines()[0].strip() if rest else ""
        return span.strip(" `\"*"), bool(span)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return (lines[-1].strip(" `\"*") if lines else ""), False


def _forms(span: str) -> set[str]:
    return {p for p in (plain(x).strip(" .()") for x in re.split(r"[,;/\n]|\band\b", span)) if p}


def _set_f1(pred: set[str], gold: set[str]) -> float:
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    if not tp:
        return 0.0
    p, r = tp / len(pred), tp / len(gold)
    return 2 * p * r / (p + r)


def _tokens(text: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", (text or "").lower()))
    return (words - _STOP) or words


def _dice(a: str, b: str) -> float:
    ga = {a[i:i + 2] for i in range(len(a) - 1)}
    gb = {b[i:i + 2] for i in range(len(b) - 1)}
    return 2 * len(ga & gb) / (len(ga) + len(gb)) if ga and gb else 0.0


def _cuts(syllables: list[str]) -> set[int]:
    out, pos = set(), 0
    for s in syllables[:-1]:
        pos += len(s)
        out.add(pos)
    return out


def _score_syllabify(span: str, task: dict) -> dict:
    cand = canon(span).replace(" ", "")
    gold = task["answer"]
    letters_ok = float(plain(cand) == plain(gold))
    exact = float(cand == gold)
    led = {"exact": exact, "letters_ok": letters_ok, "boundary_f1": 0.0, "stress_ok": 0.0}
    if not letters_ok:
        return {**led, "raw": 0.0}
    parts = cand.split("-")
    syl = [p.replace("'", "") for p in parts]
    stressed = [i for i, p in enumerate(parts) if "'" in p]
    gold_parts = gold.split("-")
    gold_syl = [p.replace("'", "") for p in gold_parts]
    gold_stress = next((i for i, p in enumerate(gold_parts) if "'" in p), 0)
    pc, gc = _cuts(syl), _cuts(gold_syl)
    led["boundary_f1"] = 1.0 if not pc and not gc else _set_f1({str(c) for c in pc}, {str(c) for c in gc})

    def pos(sy, i):
        return sum(len(s) for s in sy[:i + 1])

    led["stress_ok"] = float(len(stressed) == 1 and pos(syl, stressed[0]) == pos(gold_syl, gold_stress))
    return {**led, "raw": 1.0 if exact else 0.6 * led["boundary_f1"] + 0.2 * led["stress_ok"]}


def _single_edit(head: str, form: str) -> tuple[str, str]:
    p = 0
    while p < min(len(head), len(form)) and head[p] == form[p]:
        p += 1
    s = 0
    while s < min(len(head), len(form)) - p and head[len(head) - 1 - s] == form[len(form) - 1 - s]:
        s += 1
    return head[p:len(head) - s], form[p:len(form) - s]


def _is_rule_licensed(stem: str, cand: str) -> bool:
    if not stem or not cand or cand == stem or is_suspect(cand):
        return False
    variants = [cand]
    if cand.endswith("pi") and len(cand) > 3:
        variants.append(cand[:-2])
    for g in variants:
        if g == stem:
            return True
        if _single_edit(stem, g) in _FROZEN_TRAIN_MORPH_EDITS:
            return True
    return False


def _score_set(span: str, task: dict) -> dict:
    pred, gold = _forms(span), {plain(a) for a in task["accepted"]}
    f1 = _set_f1(pred, gold)
    lf1 = _set_f1({loose(p) for p in pred}, {loose(g) for g in gold})
    led: dict[str, float] = {"exact": float(pred == gold), "set_f1": f1, "loose_f1": lf1, "raw": f1}
    if task.get("arm") == "morph_verified" and task.get("task") == "inflect":
        rejected = any(is_suspect(p) for p in pred) or not pred
        led["morph_rejected"] = float(rejected)
        if rejected:
            led["morph_licensed"] = 0.0
            led["raw"] = 0.0
            return led
        info = task.get("info") or {}
        stem = plain(info.get("stem") or "")
        if not stem:
            m = _INFLECT_STEM_RE.search(task.get("prompt") or "")
            stem = plain(m.group(1)) if m else ""
        unattested = pred - gold
        licensed_hits = sum(1 for p in unattested if _is_rule_licensed(stem, p))
        all_licensed = bool(unattested) and licensed_hits == len(unattested)
        led["morph_licensed"] = float(all_licensed or (not unattested and bool(pred)))
        if f1 == 0.0 and all_licensed:
            led["raw"] = 0.20
    return led


def _score_choice(span: str, task: dict) -> dict:
    def norm(s):
        return re.sub(r"[^a-z]", "", s.lower())

    exact = float(norm(span) in {norm(a) for a in task["accepted"]})
    return {"exact": exact, "raw": exact}


def _score_en_to_dak(span: str, task: dict) -> dict:
    cand = plain(span).strip(" .").replace(" ", "")
    gold = [plain(a).replace(" ", "") for a in task["accepted"]]
    exact = float(cand in gold)
    lmatch = float(loose(cand) in {loose(g) for g in gold})
    near = max((_dice(cand, g) for g in gold), default=0.0)
    if task.get("arm", "baseline") in ("gated", "morph_verified"):
        raw = 1.0 if exact else 0.7 if lmatch else 0.0
    else:
        raw = 1.0 if exact else 0.7 if lmatch else 0.25 * near
    return {"exact": exact, "loose_match": lmatch, "char_dice": near, "raw": raw}


def _score_gloss(span: str, task: dict) -> dict:
    pred = _tokens(span)
    best = max((_set_f1(pred, _tokens(a)) for a in task["accepted"]), default=0.0)
    return {"exact": float(best == 1.0), "token_f1": best, "raw": best}


def _score_place(span: str, task: dict) -> dict:
    """Riggs Grammar sections 48/55 pronoun marker placement (`wa`, `ya`, `ma`, `ni`)."""
    cand = plain(span).strip(" .").replace(" ", "")
    gold = [plain(a).replace(" ", "") for a in task["accepted"]]
    if not cand or is_suspect(cand):
        return {"exact": 0.0, "loose_match": 0.0, "morph_licensed": 0.0, "raw": 0.0}
    exact = float(cand in gold)
    lmatch = float(loose(cand) in {loose(g) for g in gold})
    info = task.get("info") or {}
    pat = info.get("verification_pattern") or ""
    stem = plain(info.get("stem") or "")
    affix = plain(info.get("insert") or "")
    struct_ok = False
    if pat:
        struct_ok = bool(re.match(pat, cand))
    elif stem and affix:
        struct_ok = cand in {stem[:i] + affix + stem[i:] for i in range(len(stem) + 1)}
    raw = 1.0 if exact else (0.7 if lmatch else 0.0)
    if raw == 0.0 and struct_ok and task.get("arm") == "morph_verified":
        # Valid single insertion of the requested affix into the stem at a non-attested slot:
        # bounded partial credit (0.20), never counted as exact.
        raw = 0.20
    return {
        "exact": exact,
        "loose_match": lmatch,
        "morph_licensed": float(struct_ok),
        "raw": raw,
    }


_SCORERS = {
    "syllabify": _score_syllabify,
    "inflect": _score_set,
    "root": _score_set,
    "pos": _score_choice,
    "en_to_dak": _score_en_to_dak,
    "gloss": _score_gloss,
    "lookup_gloss": _score_gloss,
    "lookup_root_gloss": _score_gloss,
    "place": _score_place,
}


def score(task: dict, completion: str) -> tuple[float, dict]:
    """Score one completion. Returns (reward, ledger)."""
    span, parse_ok = extract_answer(completion)
    led = _SCORERS[task["task"]](span, task) if span else {"exact": 0.0, "raw": 0.0}
    longest = max([len(task.get("answer") or "")] + [len(a) for a in task["accepted"]])
    ratio = len(span) / max(1, longest)
    length_mult = 1.0 if ratio <= MAX_SPAN_RATIO or len(span) <= 24 else MAX_SPAN_RATIO / ratio
    reward = led["raw"] * length_mult
    ledger = {k: float(v) for k, v in led.items()}
    ledger.update(parse_ok=float(parse_ok), answer_len=float(len(span)), length_mult=length_mult, reward=reward)
    return reward, ledger
