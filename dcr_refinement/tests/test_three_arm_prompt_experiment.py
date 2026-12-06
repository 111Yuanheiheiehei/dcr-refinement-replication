import unittest

from dcr_refinement.simulated_review_cases import CASES
from dcr_refinement.three_arm_prompt_experiment import evaluate_output, run_direct_prompt


class FakeProvider:
    def __init__(self, model):
        self.model = model
        self.requests = []

    def call(self, request):
        self.requests.append(request)
        return {"model": self.model, "usage": {"input_tokens": 10, "output_tokens": 5}}


class ThreeArmPromptTests(unittest.TestCase):
    def test_direct_prompt_is_one_call_and_private_answer_is_withheld(self):
        case = CASES["ambiguous_anomaly_check"]
        gold = {**case["model"], "constraints": case["reference_relations"]}
        provider = FakeProvider(gold)
        result = run_direct_prompt(provider, case)
        self.assertEqual(result["usage"]["calls"], 1)
        self.assertEqual(provider.requests[0]["stage"], "direct_prompt_graph")
        self.assertNotIn("answer_fact", provider.requests[0]["case"])
        self.assertNotIn("reference_relations", provider.requests[0]["case"])
        self.assertTrue(evaluate_output(result, case)["submitted_correct"])

    def test_invalid_graph_does_not_become_correct(self):
        case = CASES["clear_dual_gate"]
        result = {"status": "invalid", "model": {"events": [], "constraints": []}}
        self.assertFalse(evaluate_output(result, case)["submitted_correct"])


if __name__ == "__main__":
    unittest.main()
