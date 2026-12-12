"""Independent inflection endpoint. Never read a reward or training ledger."""
import re
from collections import Counter
from dataclasses import dataclass

from .orthography import plain


@dataclass(frozen=True)
class Judgment:
    exact: bool
    reason: str


def judge(accepted: list[str], completion: str | None) -> Judgment:
    if completion is None:
        return Judgment(False, "missing")
    # Allow renderer reasoning only before the answer. Reject extra guesses.
    text = completion.strip()
    if text.startswith("<think>"):
        text = text.partition("</think>")[2].strip()
    match = re.fullmatch(r"ANSWER[ \t]*:[ \t]*([^\r\n]+)", text, re.I)
    if not match:
        return Judgment(False, "format")
    parts = re.split(r"[,;/]|\band\b", match[1], flags=re.I)
    forms = [plain(part.strip().rstrip(".")) for part in parts]
    if any(not form.isalpha() for form in forms):
        return Judgment(False, "format")
    gold = {plain(a) for a in accepted}
    predicted = set(forms)
    if predicted == gold:
        return Judgment(True, "exact")
    if predicted < gold:
        return Judgment(False, "omitted")
    if predicted > gold:
        return Judgment(False, "extra")
    return Judgment(False, "substitution")


def grade(tasks, predictions):
    if set(predictions) != {t["id"] for t in tasks}:
        raise ValueError("Incomplete or unexpected prediction IDs")
    reasons = Counter()
    scores = {}
    for task in tasks:
        key = task["id"]
        verdict = judge(task["accepted"], predictions[key])
        reasons[verdict.reason] += 1
        scores[key] = int(verdict.exact)
    return scores, dict(sorted(reasons.items()))
