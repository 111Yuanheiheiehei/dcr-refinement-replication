import copy
import json
import tempfile
import unittest
from pathlib import Path

from dcr_refinement.agent_cases import CASES, relation
from dcr_refinement.agent_experiment import run_pilot, score
from dcr_refinement.agent_workflow import fingerprint, public_input, run_case
from dcr_refinement.model import from_dict


class ScriptedProvider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def call(self, request):
        self.requests.append(request)
        if not self.replies:
            raise AssertionError("unexpected provider call")
        return self.replies.pop(0)


def intent():
    return {"status": "clear", "goal": "Require a fresh review before sending",
            "evidence": ["Every time a document is generated, a review must be completed"],
            "preserve": ["preview remains available"], "unknowns": [],
            "scenarios": [{"id": "new_generation_blocks_old_review",
                           "trace": ["G", "R", "G", "S"], "executable": False}]}


def edit(case, second="milestone"):
    return {"base_version": fingerprint(from_dict(case["model"]).to_dict()), "patch": {"operations": [
        {"op": "add_relation", "relation": relation("response", "G", "R"),
         "evidence": "Every time a document is generated, a review must be completed"},
        {"op": "add_relation", "relation": relation(second, "R", "S"),
         "evidence": "Sending must wait for the latest review"}]}}


class AgentWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.case = copy.deepcopy(CASES["document_review"])

    def test_public_input_excludes_private_evaluation(self):
        value = public_input(self.case)
        self.assertNotIn("hidden_scenarios", value)
        self.assertNotIn("reference_relations", value)
        self.assertEqual(value["base_version"], fingerprint(value["model"]))

    def test_missing_protected_relation_rejected_before_inference(self):
        self.case["protected_relations"].append(relation("response", "G", "R"))
        with self.assertRaisesRegex(ValueError, "protected relations"):
            public_input(self.case)

    def test_scenario_can_check_executability_without_acceptance(self):
        self.assertNotIn("accepting", self.case["preserved_scenarios"][0])
        public_input(self.case)

    def test_three_roles_apply_and_hidden_checks_improve(self):
        provider = ScriptedProvider([intent(), edit(self.case), {"decision": "accept", "reason": "supported"}])
        result = run_case(provider, self.case, max_revisions=0)
        self.assertEqual(result["status"], "applied")
        self.assertEqual([r["stage"] for r in provider.requests], ["intent", "edit", "review"])
        self.assertEqual(score(result["model"], self.case)["hidden_pass"], 5)
        self.assertEqual(len(self.case["model"]["constraints"]), 2)
        self.assertNotIn("hidden_scenarios", json.dumps(provider.requests))

    def test_ambiguous_intent_does_not_edit(self):
        provider = ScriptedProvider([{"status": "needs_user", "question": "Is review mandatory?"}])
        result = run_case(provider, self.case)
        self.assertEqual(result["status"], "needs_user")
        self.assertEqual(result["model"], public_input(self.case)["model"])
        self.assertEqual(len(provider.requests), 1)

    def test_reviewer_cannot_override_failed_tool(self):
        bad = edit(self.case, "condition")
        provider = ScriptedProvider([intent(), bad, {"decision": "accept", "reason": "looks fine"}])
        result = run_case(provider, self.case, max_revisions=0)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(result["transcript"][-1]["effective_decision"], "retry_edit")

    def test_reviewer_can_ask_about_protected_conflict_after_rejection(self):
        case = copy.deepcopy(self.case)
        bad = edit(case, "condition")
        provider = ScriptedProvider([
            intent(), bad,
            {"decision": "ask_user", "reason": "protected approval rule conflicts",
             "question_kind": "conflict", "question": "Should the protected approval rule remain?"},
        ])
        result = run_case(provider, case, max_revisions=1)
        self.assertEqual(result["status"], "needs_user")
        self.assertEqual(result["question_kind"], "conflict")
        self.assertEqual(result["usage"]["calls"], 3)

    def test_version_mismatch_rejected(self):
        bad = edit(self.case)
        bad["base_version"] = "outdated"
        provider = ScriptedProvider([intent(), bad, {"decision": "accept", "reason": "looks fine"}])
        self.assertEqual(run_case(provider, self.case, 0)["status"], "rejected")

    def test_one_retry_uses_tool_feedback(self):
        bad = edit(self.case, "condition")
        good = edit(self.case)
        provider = ScriptedProvider([intent(), bad, {"decision": "retry_edit", "reason": "check"},
                                     good, {"decision": "accept", "reason": "fixed"}])
        result = run_case(provider, self.case, max_revisions=1)
        self.assertEqual(result["status"], "applied")
        self.assertIn("confirmed scenario failed", provider.requests[3]["feedback"]["tool_rejection"])
        self.assertEqual(provider.requests[3]["feedback"]["reviewer_suggestion"], "check")

    def test_ablation_hides_witnesses_from_reviewer(self):
        provider = ScriptedProvider([intent(), edit(self.case),
                                     {"decision": "accept", "reason": "supported"}])
        result = run_case(provider, self.case, max_revisions=0,
                          show_obligation_witnesses=False)
        self.assertEqual(result["status"], "applied")
        self.assertNotIn("obligation_diagnostics", provider.requests[2]["tool_result"])
        self.assertIn("obligation_diagnostics", result["tool_result"])

    def test_ablation_removes_only_reviewer_suggestion(self):
        bad = edit(self.case, "condition")
        provider = ScriptedProvider([intent(), bad,
                                     {"decision": "retry_edit", "reason": "replace condition"},
                                     edit(self.case), {"decision": "accept", "reason": "fixed"}])
        result = run_case(provider, self.case, max_revisions=1,
                          forward_reviewer_feedback=False)
        self.assertEqual(result["status"], "applied")
        self.assertIsNone(provider.requests[3]["feedback"]["reviewer_suggestion"])
        self.assertIn("confirmed scenario failed", provider.requests[3]["feedback"]["tool_rejection"])

    def test_pilot_saves_private_checks_only_after_inference(self):
        provider = ScriptedProvider([intent(), edit(self.case), {"decision": "accept", "reason": "supported"}])
        with tempfile.TemporaryDirectory() as folder:
            path = run_pilot(provider, ["document_review"], Path(folder), 0)
            self.assertTrue((path / "document_review" / "held_out_evaluation.json").exists())
            public = json.loads((path / "document_review" / "public_input.json").read_text(encoding="utf-8"))
            self.assertNotIn("hidden_scenarios", public)
            self.assertEqual(len(provider.requests), 3)


if __name__ == "__main__":
    unittest.main()
