import unittest
from pathlib import Path


class TestArchive(unittest.TestCase):
    def test_archive_orders_and_senses(self):
        self.assertTrue(Path('dakota_evidence/entries.json').is_file(), 'missing training-only evidence')
        from dakota_evidence.core import PAIRS, cases, question, search, read
        self.assertEqual(len(PAIRS), 6)
        self.assertEqual(len(list(cases())), 24)
        for key in PAIRS:
            for sense in [0, 1]:
                prompt = question(key, sense)
                self.assertIn(key, prompt)
                self.assertIn('“' + PAIRS[key][sense]['pos'] + '”', prompt)
                self.assertNotIn('page_', prompt)
                entries = []
                for order in [0, 1]:
                    rows = search(key, order, key)['entries']
                    self.assertEqual([r['ref'] for r in rows], ['A','B'])
                    self.assertEqual(len(set(r['pos'] for r in rows)), 2)
                    self.assertTrue(all(set(r) == {'pos', 'ref', 'headword'} for r in rows))
                    one = read(key, order, 'A')
                    two = read(key, order, 'B')
                    self.assertNotEqual(one['gloss'], two['gloss'])
                    self.assertNotEqual(one['entry_id'], two['entry_id'])
                    entries.append([one, two])
                self.assertEqual(entries[0], entries[1][::-1])
        self.assertEqual(read('ćaġa', 0, 'B')['gloss'], 'ice')
        self.assertEqual(read('ćaġa', 0, 'A')['gloss'], 'to freeze, become ice')
    def test_sequential_contract(self):
        from dakota_evidence import core
        self.assertTrue(hasattr(core, 'step'), 'missing bound search/read episode')
        for word, sense, order in core.cases():
            expected = core.PAIRS[word][sense]
            gold = f"{expected['gloss']} (scan page {expected['scan']})"
            def act(state, tool, arg):return core.step(word,order,state,tool,arg)
            self.assertEqual(act('start','read_entry','A')[0], 'denied')
            self.assertEqual(act('start','search_entries','other')[0], 'denied')
            self.assertEqual(act('denied','search_entries',word)[0], 'denied')
            self.assertEqual(core.grade(word,sense,'start',gold),0)
            searched, result = act('start','search_entries',word)
            self.assertEqual(core.grade(word,sense,searched,gold),0)
            self.assertEqual(act(searched,'read_entry','C')[0], 'denied')
            for row in result['entries']:
                state, opened = act(searched,'read_entry',row['ref'])
                self.assertEqual(opened['pos'],row['pos'])
                self.assertEqual(core.grade(word,sense,state,gold), int(row['pos']==expected['pos']))
                self.assertEqual(core.grade(word,sense,state,gold+'?'),0)
                self.assertEqual(act(state,'read_entry',row['ref'])[0], 'denied')
