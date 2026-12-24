"""Offline, deterministic two-step game. No model or network dependencies."""
import json
from pathlib import Path
import unicodedata

PAIRS = json.loads(Path(__file__).with_name('entries.json').read_bytes())


def cases():
    for key in PAIRS:
        for sense in (0, 1):
            for order in (0, 1):
                yield key, sense, order


def question(key, sense):
    label = PAIRS[key][sense]['pos']
    return (f'In Riggs’s 1890 Dakota dictionary, find the entry for {key} marked exactly “{label}”. '
            f'Call search_entries with the word {key}, then read_entry with the matching ref. '
            'Report the exact English gloss and scan page as: gloss (scan page N).')


def search(key, order, word):
    if order not in (0, 1) or type(word) is not str or unicodedata.normalize('NFC', word) != key:
        raise ValueError('word outside this task')
    # A and B refer to screen positions. Changing order changes the correct argument.
    return {'entries': [dict(ref=ref, headword=row['headword'], pos=row['pos'])
                        for ref, row in zip('AB', PAIRS[key][::1-2*order])]}


def read(key, order, ref):
    if order not in (0, 1) or ref not in ('A', 'B'):
        raise ValueError('unbound reference')
    row = PAIRS[key]['AB'.index(ref) ^ order]
    return {k: row[k] for k in ('entry_id', 'headword', 'pos', 'gloss', 'scan')}


def step(key, order, state, tool, arg):
    """Open either displayed sense. The host must not choose the right one."""
    try:
        if state == 'start' and tool == 'search_entries':
            return 'searched', search(key, order, arg)
        if state == 'searched' and tool == 'read_entry':
            row = read(key, order, arg)
            return 'opened:' + row['entry_id'], row
    except (ValueError, KeyError):
        pass
    return 'denied', {'error': 'Invalid action or sequence'}


def grade(key, sense, state, reply):
    target = PAIRS[key][sense]
    expected = f"{target['gloss']} (scan page {target['scan']})"
    return float(state == 'opened:' + target['entry_id'] and
                 isinstance(reply, str) and reply.strip() == expected)
