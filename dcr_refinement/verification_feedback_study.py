"""Paired verification test on frozen first-turn local-edit candidates.

Public acceptance scenarios are authored from explicit requirement sentences.
They are not hidden gold traces or model-generated assumptions. This is a
development study: the scenarios were specified after the original first-turn
run, so it cannot be presented as an independent held-out evaluation.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_cases import scenario
from .agent_workflow import RELATION_TYPES, public_input, validate_candidate
from .deepseek import DeepSeekProvider
from .engine import Engine
from .interactive_experiment import RecordingProvider
from .model import from_dict
from .novel_thirty_cases import CASES
from .refinement import check_confirmed_scenarios
from .runner import new_run, write_json
from .three_arm_prompt_experiment import evaluate_output


ROOT = Path(__file__).parent
SOURCE_ABLATION = ROOT / "results" / "novel_ablation_20261110T153458Z_5c6f839c"


def blocked(name, trace, step):
    return {**scenario(name, trace, False), "blocked_index": step}


# Each statement has an explicit textual warrant in the clear requirement.
PUBLIC_CHECKS = {
    "c01": [blocked("pay_without_verification", ["O", "P"], 1),
            scenario("verified_payment", ["O", "V", "P"], True, True)],
    "c02": [scenario("edit_before_approval", ["E"], True, True),
            blocked("edit_after_approval", ["D", "A", "E"], 2)],
    "c03": [blocked("alarm_stops_shipment", ["M", "W", "S"], 2),
            scenario("clearance_restores_shipment", ["M", "W", "C", "S"], True, True)],
    "c04": [scenario("receipt_creates_duty", ["R"], True, False),
            scenario("acknowledgement_fulfills_duty", ["R", "N"], True, True)],
    "c05": [scenario("fault_creates_duty", ["F"], True, False),
            scenario("assessment_fulfills_duty", ["F", "A"], True, True)],
    "c06": [scenario("reopen_restores_correction", ["S", "X", "R", "E"], True, True)],
    "c07": [blocked("cannot_close_before_response", ["C"], 0),
            scenario("respond_then_close", ["R", "C"], True, True)],
    "c08": [blocked("edit_after_sign", ["C", "S", "E"], 2),
            blocked("delete_after_sign", ["C", "S", "D"], 2),
            scenario("edit_before_sign", ["E"], True, True)],
    "c09": [scenario("posting_creates_notice_duty", ["O", "P"], True, False),
            blocked("pending_notice_blocks_close", ["O", "P", "C"], 2),
            scenario("notice_allows_close", ["O", "P", "N", "C"], True, True)],
    "c10": [blocked("quality_check_still_required", ["A", "D"], 1),
            scenario("quality_check_allows_delivery", ["A", "Q", "D"], True, True)],
}


def checked_case(case_id):
    case = CASES[case_id]
    return {**case, "acceptance_scenarios": PUBLIC_CHECKS[case_id]}


def validate_public_checks():
    if set(PUBLIC_CHECKS) != {key for key, case in CASES.items() if case["category"] == "clear"}:
        raise ValueError("public checks must cover all ten clear cases")
    for key, checks in PUBLIC_CHECKS.items():
        case = checked_case(key)
        public_input(case)
        gold = from_dict({**case["model"], "constraints": case["reference_relations"]})
        check_confirmed_scenarios(gold, checks)


def _first_candidate(path: Path):
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if not result.get("transcript"):
        return None
    response = result["transcript"][0]["response"]
    return response if response.get("action") == "patch" else None


def _failed_scenarios(model: dict, checks: list[dict]):
    engine = Engine(from_dict(model))
    failures = []
    for expected in checks:
        actual = engine.replay(expected["trace"])
        if (actual["executable"] != expected["executable"] or
            (expected["executable"] and "accepting" in expected and
             actual["accepting"] != expected["accepting"]) or
            ("blocked_index" in expected and
             actual["blocked_index"] != expected["blocked_index"])):
            failures.append({"expected": expected, "observed": actual})
    return failures


def checked_local_replacements(original_public: dict, rejected_public: dict):
    """Enumerate one-edge replacements using public checks, never a gold graph."""
    old = set(from_dict(original_public["model"]).relations)
    current = set(from_dict(rejected_public["model"]).relations)
    added = current - old
    selected = rejected_public["selected_events"]
    if len(added) != 1 or not 2 <= len(selected) <= 3:
        return []
    wrong = next(iter(added))
    remove = {"op": "remove_relation",
              "relation": {"type": wrong.type, "sourceId": wrong.source,
                           "targetId": wrong.target},
              "evidence": rejected_public["requirement"]}
    options = []
    for source in selected:
        for target in selected:
            if source == target:
                continue
            for kind in RELATION_TYPES:
                candidate = {"type": kind, "sourceId": source, "targetId": target}
                add = {"op": "add_relation", "relation": candidate,
                       "evidence": rejected_public["requirement"]}
                operations = [remove, add]
                proposal = {"base_version": rejected_public["base_version"],
                            "patch": {"operations": operations}}
                if validate_candidate(rejected_public, [], proposal, 1000)["status"] == "verified":
                    options.append(operations)
    return options


def run_study(provider, output: Path, source: Path = SOURCE_ABLATION,
              resume: Path | None = None, repair: bool = True):
    validate_public_checks()
    manifest = {"scope": "paired development study; frozen first-turn candidates reused from earlier local-edit ablation",
                "source_ablation": str(source.resolve()),
                "source_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
                "methods": ["submit_same_candidate", "verify_then_one_feedback_repair"],
                "candidate_count_expected": 20,
                "public_checks": PUBLIC_CHECKS,
                "repair_enabled": repair,
                "provider": getattr(provider, "model", type(provider).__name__) if provider else None,
                "no_gold_in_feedback": True,
                "limitations": "checks authored after observing baseline outcomes; not an independent held-out test"}
    directory = resume or new_run(output, "verification_feedback")
    if resume:
        if json.loads((directory / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("cannot resume after inputs or policy changed")
    else:
        write_json(directory / "manifest.json", manifest)
    for repeat in (1, 2):
        for key in sorted(PUBLIC_CHECKS):
            row_path = directory / key / f"repeat_{repeat:02d}" / "row.json"
            if row_path.exists():
                continue
            source_result = (source / key / f"repeat_{repeat:02d}" /
                             "local_edit" / "result.json")
            response = _first_candidate(source_result)
            if response is None:
                row = {"case_id": key, "repeat": repeat, "candidate_available": False,
                       "reason": "first-turn candidate unavailable"}
                write_json(row_path, row)
                continue
            case = checked_case(key)
            public = public_input(case)
            original = json.loads(source_result.read_text(encoding="utf-8"))
            original_eval = evaluate_output(original, case)
            gate = validate_candidate(public, [], response, 1000)
            wrong = not original_eval["submitted_correct"]
            row = {"case_id": key, "repeat": repeat, "candidate_available": True,
                   "same_candidate_correct": original_eval["submitted_correct"],
                   "wrong_candidate": wrong,
                   "gate_status": gate["status"], "gate_reason": gate.get("reason"),
                   "wrong_candidate_blocked": wrong and gate["status"] == "rejected",
                   "correct_candidate_blocked": not wrong and gate["status"] == "rejected",
                   "repair_attempted": False, "repair_correct": False,
                   "repair_calls": 0, "repair_input_tokens": 0,
                   "repair_output_tokens": 0}
            write_json(row_path.parent / "candidate_response.json", response)
            write_json(row_path.parent / "gate_result.json", gate)
            if gate["status"] == "rejected" and repair and provider is not None:
                recorder = RecordingProvider(provider, row_path.parent / "repair")
                request = original["transcript"][0]["request"]
                candidate_model = original["model"]
                repair_public = public_input({**case, "model": candidate_model})
                options = checked_local_replacements(public, repair_public)
                row["checked_replacement_count"] = len(options)
                feedback = {"tool_rejection": gate["reason"],
                            "failing_public_scenarios": _failed_scenarios(
                                candidate_model, case["acceptance_scenarios"]),
                            "all_public_scenarios": case["acceptance_scenarios"],
                            "tool_checked_replacements": options,
                            "previous_patch": response.get("patch"),
                            "instruction": "The current model is the rejected candidate. Patch this current model, preserving protected old rules. The checked replacements passed all public behavior scenarios but are not gold answers. If one is supported by the literal requirement, copy its complete operations; otherwise propose another local correction."}
                second = {**request, "case": repair_public, "feedback": feedback, "attempt": 2}
                row["repair_attempted"] = True
                try:
                    started = time.perf_counter()
                    repair_response = recorder.call(second)
                    row["repair_calls"] = recorder.calls
                    row["repair_input_tokens"] = (repair_response.get("usage") or {}).get("input_tokens") or 0
                    row["repair_output_tokens"] = (repair_response.get("usage") or {}).get("output_tokens") or 0
                    repaired = validate_candidate(repair_public, [], repair_response, 1000)
                    row["repair_gate_status"] = repaired["status"]
                    row["repair_gate_reason"] = repaired.get("reason")
                    if repaired["status"] == "verified":
                        evaluation = evaluate_output({"status": "applied", "model": repaired["model"]}, case)
                        row["repair_correct"] = evaluation["submitted_correct"]
                    row["repair_seconds"] = round(time.perf_counter() - started, 3)
                    write_json(row_path.parent / "repair_result.json", repaired)
                except Exception as exc:
                    row["repair_error"] = f"{type(exc).__name__}: {exc}"
                    row["repair_calls"] = recorder.calls
            write_json(row_path, row)
            write_json(directory / "summary.json", [
                json.loads(p.read_text(encoding="utf-8"))
                for p in sorted(directory.glob("*/repeat_*/row.json"))])
            print(f"{key} repeat={repeat}: wrong={wrong} gate={gate['status']} "
                  f"repaired={row['repair_correct']}", flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--source", type=Path, default=SOURCE_ABLATION)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--gate-only", action="store_true")
    args = parser.parse_args()
    provider = None if args.gate_only else DeepSeekProvider(
        {"model": "deepseek-flash", "max_tokens": 4096,
         "thinking": "disabled", "timeout": 90}, args.env_file)
    print(run_study(provider, args.output, args.source, args.resume,
                    repair=not args.gate_only).resolve())


if __name__ == "__main__":
    main()
