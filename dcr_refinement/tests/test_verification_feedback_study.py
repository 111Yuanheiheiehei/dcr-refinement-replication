import unittest

from dcr_refinement.agent_workflow import public_input, validate_candidate
from dcr_refinement.model import from_dict
from dcr_refinement.refinement import apply_patch
from dcr_refinement.verification_feedback_study import (
    checked_case, checked_local_replacements, validate_public_checks)


class VerificationFeedbackTests(unittest.TestCase):
    def test_authored_public_checks_fit_reference(self):
        validate_public_checks()

    def test_wrong_condition_can_be_replaced_with_exclusion(self):
        case = checked_case("c02")
        original = public_input(case)
        wrong = apply_patch(from_dict(original["model"]), {"operations": [{
            "op": "add_relation", "relation": {"type": "condition",
                                            "sourceId": "A", "targetId": "E"},
            "evidence": case["requirement"]}]}, case["protected_relations"])
        rejected = public_input({**case, "model": wrong.to_dict()})
        options = checked_local_replacements(original, rejected)
        self.assertTrue(any(any(op["op"] == "add_relation" and
                                op["relation"]["type"] == "exclude" and
                                op["relation"]["sourceId"] == "A" and
                                op["relation"]["targetId"] == "E" for op in option)
                            for option in options))
        for operations in options:
            result = validate_candidate(rejected, [],
                                        {"base_version": rejected["base_version"],
                                         "patch": {"operations": operations}}, 1000)
            self.assertEqual(result["status"], "verified")

    def test_wrong_response_can_be_replaced_with_inclusion(self):
        case = checked_case("c06")
        original = public_input(case)
        wrong = apply_patch(from_dict(original["model"]), {"operations": [{
            "op": "add_relation", "relation": {"type": "response",
                                            "sourceId": "R", "targetId": "E"},
            "evidence": case["requirement"]}]}, case["protected_relations"])
        rejected = public_input({**case, "model": wrong.to_dict()})
        options = checked_local_replacements(original, rejected)
        self.assertTrue(any(any(op["op"] == "add_relation" and
                                op["relation"]["type"] == "include" and
                                op["relation"]["sourceId"] == "R" and
                                op["relation"]["targetId"] == "E" for op in option)
                            for option in options))


if __name__ == "__main__":
    unittest.main()
