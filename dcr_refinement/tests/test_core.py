import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from dcr_refinement.dataset import discover, load_model, load_xml
from dcr_refinement.engine import Engine
from dcr_refinement.evaluation import align_events, evaluate, structural_scores
from dcr_refinement.model import Marking, behavior_blockers, from_dict, structural_issues
from dcr_refinement.providers import CommandProvider, RecordedProvider
from dcr_refinement.refinement import apply_patch, check_confirmed_scenarios


def model(relations=(), included=("A", "B"), pending=(), executed=()):
    return from_dict({"events": [{"id": i, "label": i} for i in ("A", "B")],
                      "constraints": [{"type": k, "sourceId": a, "targetId": b} for k, a, b in relations],
                      "marking": {"included": list(included), "pending": list(pending), "executed": list(executed)}})


class ModelTests(unittest.TestCase):
    def test_alias_and_precondition(self):
        m = model([("inclusion", "A", "B"), ("exclusion", "B", "A"), ("pre-condition", "A", "B")])
        self.assertEqual({r.type for r in m.relations}, {"include", "exclude", "condition", "milestone"})

    def test_missing_marking_not_invented(self):
        m = from_dict({"events": [{"id": "A"}], "constraints": []})
        self.assertIsNone(m.marking)
        with self.assertRaises(ValueError):
            Engine(m)

    def test_nested_preserved_but_not_executed(self):
        m = from_dict({"events": [{"id": "S", "events": [{"id": "A"}]}], "constraints": []})
        self.assertEqual(m.events[1].parent, "S")
        self.assertTrue(behavior_blockers(m))

    def test_bad_references_and_duplicate_ids(self):
        m = model([("response", "A", "missing")])
        m.events.append(m.events[0])
        self.assertEqual(len(structural_issues(m)), 2)

    def test_roundtrip(self):
        m = model([("response", "A", "B")], pending=["B"])
        self.assertEqual(from_dict(m.to_dict()).to_dict(), m.to_dict())

    def test_guards_rejected(self):
        d = model().to_dict()
        d["constraints"] = [{"type": "response", "sourceId": "A", "targetId": "B", "guard": "x>0"}]
        with self.assertRaises(ValueError):
            Engine(from_dict(d))

    def test_marking_not_string(self):
        with self.assertRaises(ValueError):
            Marking.from_dict({"executed": [], "included": "AB", "pending": []})


class EngineTests(unittest.TestCase):
    def test_condition(self):
        e = Engine(model([("condition", "A", "B")]))
        self.assertFalse(e.replay(["B"])["executable"])
        self.assertTrue(e.replay(["A", "B"])["accepting"])

    def test_excluded_condition_ignored(self):
        e = Engine(model([("condition", "A", "B")], included=["B"]))
        self.assertTrue(e.enabled(e.initial, "B"))

    def test_response_obligation(self):
        e = Engine(model([("response", "A", "B")]))
        self.assertFalse(e.replay(["A"])["accepting"])
        self.assertTrue(e.replay(["A", "B"])["accepting"])

    def test_self_response_remains_pending(self):
        e = Engine(model([("response", "A", "A")]))
        self.assertFalse(e.replay(["A", "A"])["accepting"])

    def test_pending_exclusion_and_reinclusion(self):
        e = Engine(model([("response", "A", "B"), ("include", "A", "B")], included=["A"], pending=["B"]))
        self.assertTrue(e.accepting(e.initial))
        self.assertFalse(e.replay(["A"])["accepting"])
        self.assertTrue(e.replay(["A", "B"])["accepting"])

    def test_exclude_retains_pending(self):
        e = Engine(model([("exclude", "A", "B")], pending=["B"]))
        state = e.step(e.initial, "A")
        self.assertIn("B", state.pending)
        self.assertTrue(e.accepting(state))

    def test_milestone(self):
        e = Engine(model([("milestone", "A", "B")], pending=["A"]))
        self.assertFalse(e.enabled(e.initial, "B"))
        self.assertTrue(e.replay(["A", "B"])["executable"])

    def test_excluded_milestone_ignored(self):
        e = Engine(model([("milestone", "A", "B")], included=["B"], pending=["A"]))
        self.assertTrue(e.enabled(e.initial, "B"))

    def test_deadlock_with_pending(self):
        e = Engine(model([("condition", "A", "B"), ("condition", "B", "A")], pending=["B"]))
        result = e.explore()
        self.assertTrue(result["complete"])
        self.assertEqual(result["deadlocks"][0]["trace"], [])

    def test_no_pending_not_deadlock(self):
        e = Engine(model([("condition", "A", "B"), ("condition", "B", "A")]))
        self.assertEqual(e.explore()["deadlocks"], [])

    def test_noncompletion_without_deadlock(self):
        e = Engine(model([("condition", "B", "B")], pending=["B"]))
        result = e.explore()
        self.assertFalse(result["deadlocks"])
        self.assertTrue(result["unfinishable_states"])

    def test_truncation_never_proves_completion(self):
        result = Engine(model()).explore(max_states=1)
        self.assertFalse(result["complete"])
        self.assertIsNone(result["unfinishable_states"])

    def test_conflicting_include_exclude_rejected(self):
        with self.assertRaises(ValueError):
            Engine(model([("include", "A", "B"), ("exclude", "A", "B")]))


class EvaluationTests(unittest.TestCase):
    def test_different_ids_match_unique_labels(self):
        reference = model([("condition", "A", "B")])
        pred = from_dict({"events": [{"id": "X", "label": " a "}, {"id": "Y", "label": "b"}],
                          "constraints": [{"type": "condition", "sourceId": "X", "targetId": "Y"}]})
        self.assertEqual(structural_scores(pred, reference)["relations"]["f1"], 1)

    def test_ambiguous_labels_unmatched(self):
        p = from_dict({"events": [{"id": "X", "label": "A"}, {"id": "Y", "label": "A"}], "constraints": []})
        self.assertEqual(align_events(p, model()), {})

    def test_invalid_alignment(self):
        with self.assertRaises(ValueError):
            align_events(model(), model(), {"A": "B", "B": "B"})

    def test_wrong_direction_penalized(self):
        p = model([("condition", "B", "A")])
        r = model([("condition", "A", "B")])
        self.assertEqual(structural_scores(p, r)["relations"]["f1"], 0)

    def test_scenario_and_missing_event(self):
        ref = model([("response", "A", "B")])
        scenarios = [{"id": "obligation", "trace": ["A"], "executable": True, "accepting": False}]
        self.assertEqual(evaluate(model(), ref, scenarios)["behavior"]["pass_rate"], 0)
        pred = from_dict({"events": [{"id": "X"}], "constraints": [],
                          "marking": {"executed": [], "pending": [], "included": ["X"]}})
        self.assertEqual(evaluate(pred, ref, scenarios)["behavior"]["pass_rate"], 0)

    def test_inconsistent_reference_scenario_not_scored(self):
        s = [{"id": "bad", "trace": ["A"], "executable": True, "accepting": False}]
        self.assertEqual(evaluate(model(), model(), s)["behavior"]["status"], "invalid_or_unsupported_reference_scenarios")


class PatchTests(unittest.TestCase):
    def test_update_roles_preserves_id_and_original(self):
        original = model()
        changed = apply_patch(original, {"operations": [{"op": "update_event", "id": "A", "changes": {"roles": ["User"]}, "evidence": "actor confirmed"}]})
        self.assertEqual(changed.events[0].roles, ("User",))
        self.assertEqual(original.events[0].roles, ())
        self.assertEqual(changed.events[0].id, "A")

    def test_update_cannot_change_identity(self):
        with self.assertRaises(ValueError):
            apply_patch(model(), {"operations": [{"op": "update_event", "id": "A", "changes": {"id": "X"}, "evidence": "bad"}]})

    def test_confirmed_behavior_regression(self):
        scenario = {"id": "optional", "trace": ["A"], "executable": True, "accepting": True}
        check_confirmed_scenarios(model(), [scenario])
        with self.assertRaises(ValueError):
            check_confirmed_scenarios(model([("response", "A", "B")]), [scenario])

    def test_atomic_failure(self):
        m = model()
        before = copy.deepcopy(m.to_dict())
        patch = {"operations": [{"op": "add_relation", "relation": {"type": "response", "sourceId": "A", "targetId": "B"}, "evidence": "confirmed"},
                                {"op": "remove_event", "id": "B", "evidence": "bad"}]}
        with self.assertRaises(ValueError):
            apply_patch(m, patch)
        self.assertEqual(m.to_dict(), before)

    def test_protected_rule(self):
        m = model([("condition", "A", "B")])
        r = {"type": "condition", "sourceId": "A", "targetId": "B"}
        with self.assertRaises(ValueError):
            apply_patch(m, {"operations": [{"op": "remove_relation", "relation": r, "evidence": "bad"}]}, [r])

    def test_evidence_required(self):
        with self.assertRaises(ValueError):
            apply_patch(model(), {"operations": [{"op": "set_marking", "marking": {}}]})

    def test_successful_patch(self):
        result = apply_patch(model(), {"operations": [{"op": "add_relation", "relation": {"type": "response", "sourceId": "A", "targetId": "B"}, "evidence": "confirmed obligation"}]})
        self.assertFalse(Engine(result).replay(["A"])["accepting"])


class DatasetProviderTests(unittest.TestCase):
    def test_parts_ignored_and_ambiguity_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "case"
            d.mkdir()
            for name in ("main.json", "main.txt", "001part1.json", "001part1.txt"):
                (d / name).write_text("{}", encoding="utf-8")
            self.assertEqual(discover(Path(tmp))[0].json_model.name, "main.json")
            (d / "second.json").write_text("{}", encoding="utf-8")
            (d / "second.txt").write_text("text", encoding="utf-8")
            self.assertTrue(discover(Path(tmp))[0].issues)

    def test_xml_marking_and_namespace(self):
        xml = '<dcrgraph xmlns="urn:test"><specification><resources><events><event id="A"/></events></resources><constraints/></specification><runtime><marking><executed/><included><event id="A"/></included><pendingResponses><event id="A"/></pendingResponses></marking></runtime></dcrgraph>'
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.xml"
            p.write_text(xml, encoding="utf-8")
            result = load_xml(p)
            self.assertEqual(result.marking.pending, frozenset({"A"}))
            self.assertFalse(Engine(result).accepting(result.marking))

    def test_recorded_requires_matching_stage(self):
        with self.assertRaises(ValueError):
            RecordedProvider([{"stage": "generate", "response": {}}]).call({"stage": "refine"})

    def test_command_provider(self):
        p = CommandProvider([sys.executable, "-c", "import sys,json; x=json.load(sys.stdin); print(json.dumps({'stage':x['stage']}))"])
        self.assertEqual(p.call({"stage": "generate"}), {"stage": "generate"})

    def test_command_timeout(self):
        p = CommandProvider([sys.executable, "-c", "import time; time.sleep(2)"], timeout=0.05)
        with self.assertRaises(subprocess.TimeoutExpired):
            p.call({})

    def test_command_error_does_not_expose_stderr(self):
        p = CommandProvider([sys.executable, "-c", "import sys; print('secret',file=sys.stderr); sys.exit(2)"])
        with self.assertRaisesRegex(RuntimeError, "code 2") as caught:
            p.call({})
        self.assertNotIn("secret", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
