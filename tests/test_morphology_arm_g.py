"""Tests for Experiment 1 Arm G morphology verifier wiring and frozen train-only rule table."""
from __future__ import annotations

import pytest

from lexgym.scoring import SCORER_VERSIONS, score, scorer_version


def test_morphology_verified_arm_g_probes():
    """Verify Arm G ('morph_verified'):
    - known valid exact inflected forms earn 1.0
    - invalid / out-of-alphabet forms earn 0.0
    - unattested but rule-licensed forms earn explicit partial licensing credit (never 1.0)
    - non-inflect tasks stay identical to gated arm (unchanged scores elsewhere)
    """
    assert "morph_verified" in SCORER_VERSIONS
    assert scorer_version("morph_verified") != scorer_version("gated")
    assert scorer_version("morph_verified") != scorer_version("baseline")

    # 1. Known valid inflected form -> 1.0
    t_inf = {
        "task": "inflect",
        "prompt": "Give the inflected form or forms that Riggs lists under the Dakota word: abahda (v. a.)",
        "answer": "awabahda",
        "accepted": ["awabahda"],
        "arm": "morph_verified",
        "info": {"entry_id": "p95_e9", "family": "abahda"},
    }
    r_exact, led_exact = score(t_inf, "ANSWER: awabahda")
    assert r_exact == pytest.approx(1.0)
    assert led_exact["exact"] == 1.0

    # 2. Invalid / out-of-alphabet form -> 0.0 (rejected)
    r_bad, led_bad = score(t_inf, "ANSWER: awabahda999")
    assert r_bad == 0.0
    assert led_bad["morph_rejected"] == 1.0

    # 3. Unattested but rule-licensed form (e.g., inserting admitted 'wa'/'ma'/'uŋ' into stem 'abahda' -> 'abamahda')
    # Under gated/baseline, unattested non-gold earns 0.0; under morph_verified, earns small bounded rule-licensing signal (<0.5)
    t_inf_gated = dict(t_inf, arm="gated")
    r_unatt_gated, _ = score(t_inf_gated, "ANSWER: abamahda")
    r_unatt_g, led_g = score(t_inf, "ANSWER: abamahda")
    assert r_unatt_gated == 0.0
    assert 0.0 < r_unatt_g <= 0.25
    assert led_g["exact"] == 0.0
    assert led_g["morph_licensed"] == 1.0

    # 4. Out-of-scope / totally unrelated stem -> 0.0 even under morph_verified
    r_unrel, led_unrel = score(t_inf, "ANSWER: zzzzz")
    assert r_unrel == 0.0
    assert led_unrel["morph_licensed"] == 0.0

    # 5. Unchanged scores on other tasks (syllabify, pos, en_to_dak, gloss)
    t_e2d_gated = {"task": "en_to_dak", "answer": "śuŋka", "accepted": ["śuŋka"], "arm": "gated", "info": {}}
    t_e2d_g = dict(t_e2d_gated, arm="morph_verified")
    assert score(t_e2d_g, "ANSWER: śuŋkata")[0] == pytest.approx(score(t_e2d_gated, "ANSWER: śuŋkata")[0])
    assert score(t_e2d_g, "ANSWER: śuŋka")[0] == pytest.approx(score(t_e2d_gated, "ANSWER: śuŋka")[0])
