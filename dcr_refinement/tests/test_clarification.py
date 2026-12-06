import copy
import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from dcr_refinement.clarification import answer, difference, prepare, question
from dcr_refinement.clarification_cases import cases, gold
from dcr_refinement.clarification_experiment import proposal_request, run
from dcr_refinement.model import from_dict


class ClarificationTests(unittest.TestCase):
    def setUp(self):
        self.case = next(cases())
        self.model = from_dict(self.case["model"])
        self.proposal = {"question": "Is viewing mandatory?", "preferred_id": "condition",
                         "candidates": [self.candidate("condition"), self.candidate("response")]}

    def candidate(self, kind):
        return {"id": kind, "meaning": kind, "evidence": self.case["requirement"],
                "patch": {"operations": [{"op": "add_relation", "evidence": self.case["requirement"],
                                          "relation": {"type": kind, "sourceId": "A", "targetId": "B"}}]}}

    def session(self):
        return prepare(self.model, self.case["requirement"], self.proposal, protected=self.case["protected"])

    def test_witness_is_replayable(self):
        s = self.session()
        self.assertEqual(s["status"], "awaiting_answer")
        w = s["comparisons"][0]
        self.assertEqual(w["status"], "different")
        self.assertNotEqual((w["left"]["executable"], w["left"]["accepting"]),
                            (w["right"]["executable"], w["right"]["accepting"]))

    def test_equivalent_and_bound(self):
        self.assertEqual(difference(self.model, self.model)["status"], "equivalent")
        self.assertEqual(difference(self.model, self.model, 1)["status"], "unknown")

    def test_unsupported(self):
        self.model.marking = None
        self.assertEqual(difference(self.model, self.model)["status"], "unknown")

    def test_apply_and_preserve_original(self):
        original = self.model.to_dict()
        result = answer(self.session(), "condition", "Viewing is optional but requires metadata")
        self.assertEqual(result["status"], "applied")
        self.assertEqual(difference(from_dict(result["model"]), gold(self.case))["status"], "equivalent")
        self.assertEqual(self.model.to_dict(), original)

    def test_defer(self):
        for choice in ("none", "unknown"):
            result = answer(self.session(), choice, "Not sure")
            self.assertEqual(result["status"], "deferred")
            self.assertEqual(result["model"], self.model.to_dict())

    def test_unknown_choice(self):
        with self.assertRaises(ValueError):
            answer(self.session(), "missing", "yes")

    def test_empty_answer(self):
        with self.assertRaises(ValueError):
            answer(self.session(), "condition", "")

    def test_invalid_evidence_rejected(self):
        self.proposal["candidates"][0]["evidence"] = "fabricated"
        self.assertEqual(len(self.session()["invalid_candidates"]), 1)

    def test_duplicates_rejected(self):
        self.proposal["candidates"][1]["id"] = "condition"
        with self.assertRaises(ValueError):
            self.session()

    def test_protected_relation(self):
        self.proposal["candidates"][0]["patch"]["operations"].append(
            {"op": "remove_relation", "evidence": "test", "relation": self.case["protected"][0]})
        self.assertEqual(len(self.session()["invalid_candidates"]), 1)

    def test_equivalent_does_not_force_question(self):
        self.proposal["candidates"][1] = copy.deepcopy(self.proposal["candidates"][0])
        self.proposal["candidates"][1]["id"] = "duplicate_behavior"
        s = self.session()
        self.assertEqual(s["status"], "no_behavior_difference")
        with self.assertRaises(ValueError):
            answer(s, "condition", "yes")

    def test_no_private_leakage(self):
        request = json.dumps(proposal_request(self.case))
        self.assertNotIn(self.case["private_business_brief"], request)
        self.assertNotIn("private_target_types", request)

    def test_guidance_only_adds_witnesses(self):
        s = self.session()
        generic, guided = question(s, False), question(s)
        self.assertTrue(guided.pop("verified_behavior_examples"))
        self.assertEqual(generic, guided)

    def test_fixture_gold_supported(self):
        for case in cases():
            self.assertEqual(difference(gold(case), gold(case))["status"], "equivalent")

    def test_incomplete_verification_does_not_commit(self):
        result = answer(self.session(), "condition", "yes", max_states=1)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["model"], self.model.to_dict())

    def test_experiment_persists_all_stages(self):
        proposal = self.proposal

        class FakeProvider:
            def call(self, request):
                if request["stage"] == "propose_clarification":
                    self_request = json.dumps(request)
                    assert "private_business_brief" not in self_request
                    return proposal
                return {"choice": "condition", "answer": "Viewing is optional"}

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with patch("dcr_refinement.clarification_experiment.new_run", return_value=output), \
                 patch("dcr_refinement.clarification_experiment.cases", return_value=[self.case]), \
                 patch("dcr_refinement.clarification_experiment.applicability", return_value=[]), \
                 patch("builtins.print"):
                run(FakeProvider())
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(metrics["usage"]["calls"], 3)
            self.assertTrue(metrics["cases"][0]["outcomes"]["guided"]["success"])
            self.assertTrue((output / "S01" / "guided.result.json").exists())

    def test_experiment_retains_provider_failure(self):
        class FailingProvider:
            def call(self, request):
                raise RuntimeError("network unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            with patch("dcr_refinement.clarification_experiment.new_run", return_value=output), \
                 patch("dcr_refinement.clarification_experiment.cases", return_value=[self.case]), \
                 patch("dcr_refinement.clarification_experiment.applicability", return_value=[]), \
                 patch("builtins.print"):
                run(FailingProvider())
            manifest = json.loads((output / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "completed_with_errors")
            self.assertTrue((output / "S01" / "proposal.error.json").exists())


if __name__ == "__main__":
    unittest.main()
