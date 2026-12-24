"""Project six training homographs; never consult an evaluation split."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'riggs1890_lexgym' / 'riggs1890_lexgym'
KEYS = ('ćaġa', 'maġaźu', 'iyoyanpa', 'oide', 'ćanhdeśka', 'iyokaduza')
PINS = {'rl_train.jsonl.gz': 'e4da6a7e0e66e93e30ac28a0ff8843cc67fc2d33c78fe50f91140b23583283ba',
        'lookup_index.json.gz': '0835b230f05e198699f0e5e392093c7db9472bea9525fcc1ce49d566432cf916'}


def project():
    for name, pin in PINS.items():
        if hashlib.sha256((SOURCE / 'data' / name).read_bytes()).hexdigest() != pin:
            raise ValueError(f'Upstream artifact changed: {name}')
    import runpy
    source = SOURCE / 'orthography.py'
    if hashlib.sha256(source.read_bytes()).hexdigest() != '6be672b1ac49137df7ea168c375ef244d21da82a4b1f9e62bda61d089754bf96':
        raise ValueError('Upstream orthography changed')
    orthography = runpy.run_path(str(source))
    plain, is_suspect = orthography['plain'], orthography['is_suspect']
    with gzip.open(SOURCE / 'data/lookup_index.json.gz') as file:
        index = json.load(file)
    with gzip.open(SOURCE / 'data/rl_train.jsonl.gz') as file:
        train = [json.loads(line) for line in file]
    if any(t['split'] != 'train' for t in train):
        raise ValueError('non-training record')
    pos = {r['info']['entry_id']: r['answer'] for r in train if r['task'] == 'pos'}
    pairs = {k: [] for k in KEYS}
    for t in train:
        i = t['info']
        word = i.get('target_plain')
        if t['task'] != 'lookup_gloss' or word not in pairs:
            continue
        ref = i['entry_id']
        label = pos[ref]
        suffix = f", {label}, {t['answer']} (scan page {i['page']})"
        matches = [x.removesuffix(suffix) for x in index[word] if x.endswith(suffix)]
        if len(matches) != 1 or len(index[word]) != 2 or i['confidence'] < 0.95:
            raise ValueError('ambiguous or low-confidence entry')
        if plain(matches[0]) != word or is_suspect(matches[0]) or ref != i['target_entry_id']:
            raise ValueError('headword or evidence mismatch')
        pairs[word].append(dict(entry_id=ref, scan=i['page'], image=i['source_image'],
                                headword=matches[0], pos=label, gloss=t['answer']))
    for entries in pairs.values():
        if len(entries) != 2 or any(len({e[k] for e in entries}) != 2 for k in ('entry_id', 'pos', 'gloss')):
            raise ValueError('unusable pair')
    return json.dumps(pairs, indent=2, ensure_ascii=False) + '\n'


if __name__ == '__main__':
    dest = HERE / 'dakota_evidence/entries.json'
    text = project()
    if sys.argv[1:] == ['--check']:
        if dest.read_text() != text:
            raise SystemExit('projection mismatch')
        print('Exact training projection:', len(KEYS), 'pairs')
    elif len(sys.argv) == 1:
        dest.parent.mkdir(exist_ok=True)
        with dest.open('x', encoding='utf8') as file:
            file.write(text)
    else:
        raise SystemExit('usage: build_archive.py [--check]')
