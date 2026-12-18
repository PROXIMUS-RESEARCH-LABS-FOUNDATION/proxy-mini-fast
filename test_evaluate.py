import json
import tempfile
import unittest
from pathlib import Path

from cases import examples
from evaluate import blind_panel, compare, load, prompts


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.panel=blind_panel()
        self.gold={r['id']:(r['label'],1.) for r in self.panel}

    def test_split(self):
        splits=[list(examples(p)) for p in ('train','validation','test')]
        self.assertEqual([len(s) for s in splits],[96,32,48])
        self.assertEqual(len({r['prompt'] for s in splits for r in s}),176)
        self.assertEqual(len(self.gold),48)
        self.assertEqual(list(prompts(self.panel)),list(prompts(blind_panel())))
        for p in prompts(self.panel):
            self.assertEqual(set(p),{'id','prompt'})
            self.assertRegex(p['id'],r'^case-[0-9]{3}$')

    def test_changes(self):
        bad=self.gold.copy()
        k=next(key for key in bad if bad[key][0]=='B')
        bad[k]=('A',None)
        result=compare(self.panel,self.gold,bad)
        self.assertEqual(result['candidate']['incorrect_settlements'],[k])
        self.assertEqual(result['regressions'],[k])
        self.assertIsNone(result['candidate']['median_ms'])
        bad[k]=('A or B',2.)
        self.assertEqual(compare(self.panel,self.gold,bad)['candidate']['invalid'],1)

    def test_invalid(self):
        rows=[dict(id=k,answer=v[0]) for k,v in self.gold.items()]
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'sample.jsonl'
            for group in (rows[:-1],rows+[rows[0]],rows+[dict(id='unknown',answer='A')],
                          [dict(rows[0],ms=-1)]+rows[1:]):
                path.write_text('\n'.join(map(json.dumps,group)))
                with self.assertRaises(ValueError):
                    load(path,self.panel)
