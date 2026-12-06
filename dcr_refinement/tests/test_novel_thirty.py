import unittest
import csv
import json
import tempfile
from pathlib import Path

from dcr_refinement.agent_workflow import public_input
from dcr_refinement.novel_thirty_cases import CASES, validate_cases
from dcr_refinement.novel_thirty_experiment import question_review
from dcr_refinement.export_novel_question_audit import export_questions


class NovelThirtyTests(unittest.TestCase):
    def test_counts_and_graphs(self):
        validate_cases()
        self.assertEqual(len(CASES), 30)
        self.assertEqual({kind: sum(c["category"] == kind for c in CASES.values())
                          for kind in ("clear", "ambiguous", "conflict")},
                         {"clear": 10, "ambiguous": 10, "conflict": 10})

    def test_private_answers_not_in_public_input(self):
        for case in CASES.values():
            public = public_input(case)
            for private in ("answer_fact", "reference_relations", "hidden_scenarios",
                            "expected_question_kind", "question_focus"):
                self.assertNotIn(private, public)

    def test_random_question_does_not_release_answer(self):
        case = CASES["a01"]
        public = public_input(case)
        self.assertFalse(question_review(public, "Could you clarify?", "obligation"))
        self.assertFalse(question_review(public, "Must we inspect before sending?", "restriction"))
        self.assertTrue(question_review(public,
                        "Must we inspect every damaged parcel even if we never send it?",
                        "obligation"))

    def test_clear_case_never_needs_simulated_answer(self):
        self.assertFalse(question_review(public_input(CASES["c01"]),
                         "Must we verify the supplier before payment?", "obligation"))

    def test_blind_question_export_hides_method_and_outcome(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "a01" / "repeat_01" / "single" / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"first_question": "Must inspection follow every flag?",
                                        "first_question_kind": "obligation",
                                        "question_approved": True,
                                        "answered": True, "status": "applied"}), encoding="utf-8")
            export_questions(root, root / "question_human_audit.csv")
            with (root / "question_blind_review.csv").open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertIn("inspection", rows[0]["agent_question"])
            self.assertNotIn("method", rows[0])
            self.assertNotIn("answer_released", rows[0])
            self.assertNotIn("automatic_gate_approved", rows[0])


if __name__ == "__main__":
    unittest.main()
