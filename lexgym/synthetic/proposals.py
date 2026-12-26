"""The teacher can propose English. Only the dictionary supplies an answer."""

import json
import re
from collections import defaultdict

# Slot abstractions from the pilot replies. An instantiated frame and an actual
# per-entry completion are counted separately in the build report.
INDUCED = {
    "gloss": [
        "What does '{}' mean in English?",
        "What is the English translation for '{}'?",
        "What does the term '{}' translate to in English?",
        "What is the meaning of the Dakota word '{}'?",
        "What is the definition of the Dakota word '{}'?",
    ],
    "en_to_dak": [
        'What is the Dakota word for "{}"?',
        'What is the Dakota word meaning "{}"?',
        'What is the Dakota term for "{}"?',
        'What is the Dakota word that means "{}"?',
        "What is the Dakota word for '{}'?",
        "What is the Dakota word meaning '{}'?",
    ],
}

# Changes of wording with a checked, entry-specific scope. Keep the original
# modifier, object and alternatives. Never apply a free substitution globally.
EQUIVALENT = {
    ("page_095_entry_011", "to cut or split the feather from a quill"): {
        'What is the Dakota word for "the act of cutting or splitting a feather from a quill"?'
    },
}

# Reversible English transformations for proposed definitions. They apply only
# to complete glosses, with all following words and prepositions left intact.
ACTIONS = {
    "cut": "cutting",
    "split": "splitting",
    "fold": "folding",
    "wade": "wading",
    "dream": "dreaming",
    "sing": "singing",
    "tie": "tying",
    "break": "breaking",
    "make": "making",
    "carry": "carrying",
    "bind": "binding",
    "walk": "walking",
    "speak": "speaking",
    "turn": "turning",
    "put": "putting",
    "throw": "throwing",
}


def rewrites(gloss):
    if gloss.endswith(" any thing"):
        for frame in INDUCED["en_to_dak"]:
            yield frame.format(gloss.removesuffix("any thing") + "anything")
    match = re.fullmatch(r"to ([a-z]+)( [a-z ]+)?", gloss)
    if match and match[1] in ACTIONS:
        tail = match[2] or ""
        if tail.startswith((" or ", " and ")):
            return
        phrase = ACTIONS[match[1]] + tail
        yield f'What is the Dakota term for the action of "{phrase}"?'
        yield f'What is the Dakota word for "the act of {phrase}"?'


def classify(entry, word, gloss, question):
    for task, slot in (("gloss", word), ("en_to_dak", gloss)):
        if any(question == f.format(slot) for f in INDUCED[task]):
            return task, "llm_direct"
    if question in rewrites(gloss) or question in EQUIVALENT.get((entry, gloss), set()):
        return "en_to_dak", "llm_reworded"
    return None


def read_replies(paths, groups, split, counts):
    accepted = defaultdict(list)
    for path in paths:
        with path.open() as handle:
            for x in map(json.loads, handle):
                eid = x["id"].removeprefix("gloss:")
                ref = groups[eid]["lookup_gloss"]
                if split(ref) != "train":
                    counts["teacher_excluded_split"] += 1
                    continue
                word = ref["info"]["target_plain"]
                if (word, ref["answer"]) != (x["word"], x["gloss"]):
                    raise ValueError("Teacher anchor disagrees with dictionary " + eid)
                for line in x["raw"].splitlines():
                    q = re.sub(r"^\s*\d+[.)]\s*", "", line).strip()
                    if not q:
                        continue
                    counts["teacher_proposed"] += 1
                    tag = classify(eid, word, ref["answer"], q)
                    if tag is None:
                        counts["teacher_unverified"] += 1
                        continue
                    task, method = tag
                    accepted[eid, task].append((q, method))
    return accepted
