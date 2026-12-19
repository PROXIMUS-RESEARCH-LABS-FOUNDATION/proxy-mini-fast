import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cases import CASES, blind_panel, prompts
from evaluate import compare, correct, expression, failures, load
from run_local import run


def answer(row):
    case = row["case"]
    if row["task"] == "patch":
        return case.fixed
    indices = failures(case)
    if row["task"] == "trace":
        return json.dumps(indices)
    args = case.inputs()[indices[0]]
    return json.dumps(dict(args=args, want=expression(case.fixed, case.domains)(args)))


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.panel = blind_panel()
        self.gold = {r["id"]: (answer(r), 1.) for r in self.panel}

    def test_panel(self):
        self.assertEqual(len(self.gold), 48)
        public = list(prompts(self.panel))
        self.assertEqual(public, list(prompts(blind_panel())))
        self.assertEqual(len({item["prompt"] for item in public}), 48)
        for item in public:
            self.assertEqual(set(item), {"id", "prompt"})
            self.assertTrue(item["id"].startswith("code-v2-"))
        self.assertEqual(sum(len(c.inputs()) for c in CASES), 186)
        for case in CASES:
            self.assertTrue(0 < len(failures(case)) < len(case.inputs()), case.name)
        report = compare(self.panel, self.gold, self.gold)
        self.assertEqual(report["candidate"]["correct"], 48)
        for task in ("trace", "test", "patch"):
            self.assertEqual(report["candidate"]["by_task"][task]["correct"], 16)

    def test_release_key(self):
        case = next(c for c in CASES if c.name == "accept_signature")
        self.assertEqual(failures(case), [7])
        self.assertTrue(correct(dict(case=case, task="test"), '{"args":[true,true,true],"want":false}'))
        self.assertTrue(correct(dict(case=case, task="patch"), "not revoked and matches and trusted"))

    def test_archive_contract(self):
        row = dict(case=CASES[0], task="trace")
        self.assertTrue(correct(row, "[7,5]"))
        self.assertFalse(correct(row, "[5,5,7]"))
        row["task"] = "test"
        self.assertTrue(correct(row, '{"args":[true,false,true],"want":false}'))
        self.assertFalse(correct(row, '{"args":[true,true,false],"want":true}'))
        self.assertFalse(correct(row, '{"args":[true,true,true],"want":0}'))
        for bad in ('{"args":[1,true,true],"want":false}',
                    '{"args":[true,true,true],"want":true,"want":false}'):
            with self.assertRaises(ValueError):
                correct(row, bad)
        row["task"] = "patch"
        self.assertTrue(correct(row, "not archived and (shared or owner)"))
        self.assertFalse(correct(row, "not archived and owner"))
        self.assertFalse(correct(row, "(not archived and (owner or shared)) + 0"))

    def test_expression_grammar(self):
        for bad in ("unknown", "True or open('file')", "owner.__class__", "1 << 40",
                    "[x for x in owner]", "owner[0]", "owner\nor shared", "256", "3**4",
                    "1.0", "True # junk", "not " * 35 + "True"):
            with self.subTest(bad=bad), self.assertRaises((ValueError, SyntaxError)):
                expression(bad, CASES[0].domains)
        self.assertEqual(expression("x or 7", ["x"])([2]), 2)
        self.assertEqual(expression("x and 7", ["x"])([0]), 0)

    def test_changes_and_failures(self):
        bad = self.gold.copy()
        for row in self.panel:
            if row["task"] == "patch":
                bad[row["id"]] = (row["case"].original, None)
        result = compare(self.panel, self.gold, bad)
        self.assertEqual(len(result["regressions"]), 16)
        self.assertIsNone(result["candidate"]["median_ms"])
        self.assertEqual(result["regressions"], compare(self.panel, bad, self.gold)["improvements"])
        self.assertEqual(compare(self.panel, bad, bad)["candidate"]["failed"], result["regressions"])
        bad["code-v2-redact-patch"] = ("secret or f()", 2.)
        self.assertEqual(compare(self.panel, self.gold, bad)["candidate"]["invalid"],
                         ["code-v2-redact-patch"])

    def test_retention(self):
        def passing(n):
            return {k: v if i < n else ("", None) for i, (k, v) in enumerate(self.gold.items())}

        for baseline, candidate, target, meets in (
                (40, 37, 37, True), (40, 36, 37, False), (25, 23, 23, True),
                (48, 44, 45, False), (48, 45, 45, True), (1, 2, 1, True),
                (0, 48, None, None)):
            with self.subTest(baseline=baseline, candidate=candidate):
                report = compare(self.panel, passing(baseline), passing(candidate))
                self.assertEqual(report["minimum_correct_for_92_pct"], target)
                self.assertIs(report["meets_92_pct"], meets)
                self.assertEqual(report["retained_answers"], min(baseline, candidate))
                self.assertEqual(report["score_retention_pct"],
                                 round(100 * candidate / baseline, 3) if baseline else None)

    def test_invalid_files(self):
        rows = [dict(id=k, answer=v[0]) for k, v in self.gold.items()]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.jsonl"
            for group in (rows[:-1], rows+[rows[0]], [dict(rows[0], id="case-001")]+rows[1:],
                          [dict(rows[0], answer=True)]+rows[1:],
                          *([dict(rows[0], ms=x)]+rows[1:] for x in (-1, True, float("nan"), float("inf")))):
                path.write_text("\n".join(map(json.dumps, group)))
                with self.assertRaises(ValueError):
                    load(path, self.panel)

    def test_loopback_runner(self):
        with patch("run_local.urllib.request.build_opener") as factory:
            def respond(request, timeout):
                self.assertEqual(request.full_url, "http://127.0.0.1:8080/v1/chat/completions")
                prompt = json.loads(request.data)["messages"][0]["content"]
                data = {"choices": [{"message": {"content": answers[prompt]}}]}
                return io.BytesIO(json.dumps(data).encode())
            answers = {p["prompt"]: self.gold[p["id"]][0] for p in prompts(self.panel)}
            factory.return_value.open.side_effect = respond
            results = list(run(8080, "test"))
            self.assertEqual({r["id"]: r["answer"] for r in results},
                             {k: a for k, (a, _) in self.gold.items()})


if __name__ == "__main__":
    unittest.main()
