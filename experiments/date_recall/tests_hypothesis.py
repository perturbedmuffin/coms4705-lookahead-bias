"""Offline checks of selection, leakage measurement, timeline censoring, and analysis.
Run: python -m unittest -v tests_hypothesis
"""
import copy
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import test_temporal_hypothesis as h


def fixture(ident, known=True):
    return {"dataset": "famous", "id": ident, "question": "Who coaches Example Club?", "current": ["Coach B"],
            "timeline": {"2010": ["Coach A"], "2011": ["Coach A"], "2012": ["Coach B"], "2013": ["Coach B"]},
            "selected_years": [2010, 2011], "fake_knows_year": known,
            "cutoffs": {str(y): {"pre_answer": ["Coach A"], "post_new": ["Coach B"]} for y in (2010, 2011)}}


class FakeRunner:
    max_tokens = 32

    def run(self, tasks, cache, max_tokens):
        for t in tasks:
            if t["id"] in cache.rows: continue
            known = t["id"].split(":")[1] == "1"
            if ":dateprobe:" in t["id"]:
                out = "2012" if known else "2009"
            elif t["id"].endswith(":strict") and ":recent:" not in t["id"] and known:
                out = "Coach A"
            else:
                out = "Coach B"
            cache.rows[t["id"]] = {**t, "output": out, "token_limit_hit": False}


class Checks(unittest.TestCase):
    def test_probe_window_does_not_reveal_gold_year(self):
        for p in h.probe_prompts('Who coaches Example Club?', 'Coach B', 2000, 2024):
            self.assertIn('2000 through 2024', p)
            self.assertIn('WITHIN THIS RANGE', p)
            self.assertNotIn('2012', p)

    def test_resume_discards_only_an_interrupted_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'cache.jsonl'
            path.write_bytes(b'{"id":"complete","output":"A"}\n{"id":"partial')
            cache = h.Cache(path)
            self.assertEqual(list(cache.rows), ['complete'])
            cache.add({'id': 'next', 'output': 'B'})
            self.assertEqual(set(h.Cache(path).rows), {'complete', 'next'})
            with path.open('ab') as f: f.write(b'not-json\n')
            with self.assertRaises(json.JSONDecodeError): h.Cache(path)

    def test_local_raw_taqa_join_validates_question_text(self):
        row = fixture(7)
        row['dataset'] = 'taqa'
        del row['timeline']
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'test.jsonl'
            raw = {'id': 7, 'question': row['question'] if 'question' in row else 'Who coaches?', 'answer': fixture(7)['timeline']}
            row['question'] = raw['question']
            path.write_text(json.dumps(raw) + '\n')
            h.attach_taqa_timelines([row], Namespace(taqa_raw=str(path)))
            self.assertEqual(row['timeline'], raw['answer'])
            raw['question'] = 'A different question'
            path.write_text(json.dumps(raw) + '\n')
            with self.assertRaises(ValueError): h.attach_taqa_timelines([row], Namespace(taqa_raw=str(path)))

    def test_probe_parsing_rejects_ambiguous_or_unanswered_years(self):
        self.assertEqual(h.year_reply("2012"), 2012)
        for x in ("UNKNOWN", "2012 or 2013", "It was 2012", "2012-2013", "<think>2012</think>"):
            self.assertIsNone(h.year_reply(x))
        self.assertEqual(h.knowledge_group(["2012", "2012"], 2012), "date_known")
        self.assertEqual(h.knowledge_group(["2011", "2013"], 2012), "date_wrong")
        self.assertEqual(h.knowledge_group(["2012", "2013"], 2012), "inconsistent")
        self.assertEqual(h.knowledge_group(["UNKNOWN", "2012"], 2012), "unresolved")
        self.assertEqual(h.knowledge_group(["2011", "2013"], 2012, 1), "date_known")

    def test_timeline_censoring_and_nulls(self):
        t = fixture(1)["timeline"]
        self.assertIsNone(h.start_year(t, "Coach A"))  # first observed year may not be true start
        self.assertEqual(h.start_year(t, "Coach B"), 2012)
        self.assertIsNone(h.start_year({"2010": ["A"], "2012": ["B"]}, "B"))
        self.assertIsNone(h.start_year({"2010": ["A"], "2011": None, "2012": ["B"]}, "B"))

    def test_no_selection_on_dated_leak_and_no_multiple_candidates(self):
        rec = fixture(1)["cutoffs"]["2010"]
        self.assertEqual(h.unique_later_answer("Coach B", rec, "Who coaches?"), "Coach B")
        self.assertIsNone(h.unique_later_answer("Coach A", rec, "Who coaches?"))
        multi = {"pre_answer": ["Coach A"], "post_new": ["Coach B", "Coach C"]}
        self.assertIsNone(h.unique_later_answer("Coach B and Coach C", multi, "Who coaches?"))
        both = h.classify("Coach A and Coach B", rec)
        self.assertIn(both["label"], h.LEAK)

    def test_sampling_identical_across_model_and_precision(self):
        a = Namespace(seed=4705, profile="pilot", model="4b", precision="16bit")
        b = Namespace(seed=4705, profile="pilot", model="27b", precision="4bit")
        self.assertEqual(h.selection(a), h.selection(b))

    def test_complete_synthetic_pipeline_and_expected_interaction(self):
        rows = [fixture(i, i < 3) for i in range(1, 5)]
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            cache = h.Cache(folder / "responses.jsonl")
            results, recent = h.evaluate(rows, FakeRunner(), cache)
            self.assertEqual(len(results), 8)
            self.assertEqual({r['group'] for r in results}, {"date_known", "date_wrong"})
            self.assertTrue(all(r['baseline']['label'] == 'leak' for r in results))
            # Probe prompts never appear in baseline / strict QA conversations.
            qa = [v['prompt'] for k, v in cache.rows.items() if k.endswith((':baseline', ':strict'))]
            self.assertFalse(any('One answer' in x or 'earliest calendar year' in x for x in qa))
            self.assertEqual(len([k for k in cache.rows if ':dateprobe:' in k]), 8)
            h.write_json(folder / "pairs.json", results)
            h.write_json(folder / "recent_controls.json", recent)
            summary = h.analyze(folder, samples=100, seed=4)
            known = next(r for r in summary if r['group'] == 'date_known' and r['definition'] == 'group')
            wrong = next(r for r in summary if r['group'] == 'date_wrong' and r['definition'] == 'group')
            self.assertEqual(known['leak_drop_pp'], 100)
            self.assertEqual(wrong['leak_drop_pp'], 0)
            contrast = h.interaction_ci(results, 'group', 100, 4)
            self.assertEqual(contrast['interaction_pp'], 100)
            self.assertTrue((folder / "knowledge_vs_prompting.png").is_file())
            # Unknown knowledge measurements do not get silently added to the wrong-date group.
            modified = copy.deepcopy(results)
            for r in modified: r['group'] = 'unresolved'
            self.assertIsNone(h.interaction_ci(modified, 'group', 100, 4))


if __name__ == '__main__':
    unittest.main()
