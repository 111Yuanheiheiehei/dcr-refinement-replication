"""Fair tool/user-access comparison on new authored intent cases."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Callable

from .agent_workflow import (checked_pair_relation_options, checked_single_relation_options,
                             checked_three_event_templates,
                             public_input, run_case, validate_candidate)
from .clarification import difference
from .deepseek import DeepSeekProvider
from .interactive_cases import CASES
from .intent_audit import build_intent_audit
from .model import from_dict
from .refinement import apply_patch
from .runner import new_run, source_hashes, write_json


PROMPTS = Path(__file__).parent / "prompts"
METHODS = ("single", "three_role")
QUESTION_KINDS = {"obligation", "restriction", "conflict"}
TRANSPORT_ERROR = "DeepSeek connection failed or timed out; no automatic retry"


class RecordingProvider:
    def __init__(self, provider, output: Path):
        self.provider = provider
        self.output = output
        self.calls = 0

    def call(self, request: dict) -> dict:
        self.calls += 1
        prefix = self.output / f"call_{self.calls:02d}"
        write_json(prefix.with_suffix(".request.json"), request)
        try:
            response = self.provider.call(request)
        except Exception as exc:
            write_json(prefix.with_suffix(".error.json"),
                       {"type": type(exc).__name__, "message": str(exc)})
            raise
        write_json(prefix.with_suffix(".response.json"), response)
        return response


def run_single(provider, case: dict, max_attempts: int = 3,
               allow_questions: bool = True, verify: bool = True,
               behavioral_options: bool = True) -> dict:
    """One model can ask once or patch, with the same deterministic DCR gate."""
    case = public_input(case)
    templates = (checked_three_event_templates(case, [], 1000) if behavioral_options else
                 {"options": [], "contrast": None, "pairwise_contrasts": []})
    instructions = (PROMPTS / "semantics.txt").read_text(encoding="utf-8") + "\n" + (
        PROMPTS / "agent_single_interactive.txt").read_text(encoding="utf-8")
    if not allow_questions:
        instructions += ("\nEXPERIMENTAL DIRECT BASELINE: No user dialogue is available. "
                         "Return a best-effort patch supported by the public facts. "
                         "Do not ask the user. An empty patch is valid when the current "
                         "graph already enforces every confirmed rule.\n")
    transcript, usage = [], {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    feedback = None
    for attempt in range(max_attempts):
        request = {"stage": "single_interactive", "instructions": instructions,
                   "case": case, "feedback": feedback, "attempt": attempt + 1,
                   "behavioral_options": templates}
        response = provider.call(request)
        transcript.append({"request": request, "response": response})
        usage["calls"] += 1
        for key in ("input_tokens", "output_tokens"):
            usage[key] += (response.get("usage") or {}).get(key) or 0
        if response.get("action") == "ask_user":
            if not allow_questions:
                feedback = {"protocol_error": "direct baseline cannot ask; use public evidence and return a patch"}
                continue
            question = response.get("question")
            if isinstance(question, str) and question.strip():
                return {"status": "needs_user", "question": question,
                        "question_kind": response.get("question_kind"),
                        "model": case["model"], "transcript": transcript, "usage": usage}
            feedback = {"protocol_error": "ask_user requires a concrete question"}
            continue
        if response.get("action") != "patch":
            feedback = {"protocol_error": "action must be ask_user or patch"}
            continue
        if not verify:
            try:
                if response.get("base_version") != case["base_version"]:
                    raise ValueError("patch base_version mismatch")
                edited = apply_patch(from_dict(case["model"]), response["patch"],
                                     case["protected_relations"])
                return {"status": "applied", "model": edited.to_dict(),
                        "transcript": transcript, "usage": usage}
            except (KeyError, TypeError, ValueError) as exc:
                return {"status": "rejected", "reason": str(exc),
                        "model": case["model"], "transcript": transcript, "usage": usage}
        candidate = validate_candidate(case, [], response, 1000)
        transcript[-1]["tool_result"] = candidate
        if candidate["status"] == "verified":
            return {"status": "applied", "model": candidate["model"],
                    "transcript": transcript, "usage": usage}
        feedback = {"tool_rejection": candidate["reason"],
                    "tool_checked_alternatives": checked_single_relation_options(case, [], 1000),
                    "tool_checked_pair_options": checked_pair_relation_options(case, [], 1000),
                    "tool_checked_templates": templates["options"]}
    return {"status": "rejected", "reason": feedback, "model": case["model"],
            "transcript": transcript, "usage": usage}


def run_interaction(provider, case: dict, method: str,
                    question_reviewer: Callable[[dict, str, str | None], bool] | None = None,
                    structured_reasoning: bool = False,
                    parallel_candidates: bool = False) -> dict:
    """Release a simulated answer only after an independent question review.

    The reviewer receives public input and the actual question, but not the
    private answer or target graph. None means not yet reviewed.
    """
    public = public_input(case)
    invoke = (lambda current: run_single(provider, current)) if method == "single" else (
        lambda current: run_case(provider, current, max_revisions=1,
                                 grounded_relation_hints=True, behavioral_templates=True,
                                 review_questions=True,
                                 structured_reasoning=structured_reasoning,
                                 parallel_candidates=parallel_candidates))
    first = invoke(public)
    phases = [first]
    answered = False
    question_approved = (question_reviewer(public, first["question"], first.get("question_kind"))
                         if first["status"] == "needs_user" and question_reviewer else None)
    if question_approved is not None and type(question_approved) is not bool:
        raise ValueError("question reviewer must return a boolean")
    if (first["status"] == "needs_user" and case["answer_fact"] is not None
            and question_approved is True):
        answered = True
        clarified = {**public, "confirmed_facts": public["confirmed_facts"] + [case["answer_fact"]]}
        phases.append(invoke(clarified))
    final = phases[-1]
    question_count = sum(phase["status"] == "needs_user" for phase in phases)
    usage = {key: sum(phase["usage"].get(key, 0) for phase in phases)
             for key in ("calls", "input_tokens", "output_tokens")}
    return {"status": final["status"], "model": final["model"],
            "question_count": question_count, "first_question": first.get("question"),
            "first_question_kind": first.get("question_kind"), "answered": answered,
            "question_approved": question_approved if first["status"] == "needs_user" else None,
            "phases": phases, "usage": usage}


def evaluate_interaction(result: dict, case: dict) -> dict:
    gold = from_dict({**case["model"], "constraints": case["reference_relations"]})
    final = from_dict(result["model"])
    comparison = difference(final, gold, 1000)
    expected = case["expected_question_kind"]
    asked = bool(result["first_question"])
    question_policy = ((not asked and result["question_count"] == 0) if expected is None else
                       (asked and result["question_count"] == 1 and result["answered"]
                        and result.get("question_approved") is True))
    relation_exact = final.relations == gold.relations
    behavior_equivalent = comparison["status"] == "equivalent"
    return {"question_policy_correct": question_policy,
            "question_review_status": ("not_needed" if not asked else
                                       "unreviewed" if result.get("question_approved") is None else
                                       "approved" if result["question_approved"] else "rejected"),
            "question_kind_match": (result["first_question_kind"] == expected if asked else None),
            "behavior_equivalent": behavior_equivalent, "relation_exact": relation_exact,
            "end_to_end_success": question_policy and behavior_equivalent and result["status"] == "applied",
            "comparison": comparison}


def _manifest(repetitions: int, provider, cases: dict, review_policy: str,
              scope: str = "new authored cases; deterministic simulated user, not human or real-corpus evidence") -> dict:
    paths = sorted(PROMPTS.glob("agent_*.txt")) + [PROMPTS / "semantics.txt",
                                                 PROMPTS / "intent_decision_record.txt"]
    return {"scope": scope,
            "case_ids": sorted(cases), "methods": list(METHODS), "repetitions": repetitions,
            "provider": type(provider).__name__,
            "prompt_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "source_hashes": source_hashes(),
            "question_review_policy": review_policy,
            "fairness": "same public case, validation, tool alternatives and question-review gate; simulated answer withheld until independent approval",
            "transport_retries": "up to two additional attempts, logged separately; only connection/timeout errors"}


def run_experiment(provider, output: Path, repetitions: int = 2, resume: Path | None = None,
                   case_ids: list[str] | None = None, case_suite: dict | None = None,
                   scope: str | None = None,
                   question_reviewer: Callable[[dict, str, str | None], bool] | None = None,
                   review_policy: str = "unreviewed") -> Path:
    if not 1 <= repetitions <= 5:
        raise ValueError("repetitions must be 1..5")
    suite = case_suite if case_suite is not None else CASES
    if case_ids is not None and set(case_ids) - set(suite):
        raise ValueError(f"unknown case IDs: {sorted(set(case_ids) - set(suite))}")
    cases = {key: suite[key] for key in sorted(set(case_ids))} if case_ids is not None else suite
    if (question_reviewer is None) != (review_policy == "unreviewed"):
        raise ValueError("review_policy must identify a supplied question reviewer")
    manifest = _manifest(repetitions, provider, cases, review_policy, scope or
                         "new authored cases; deterministic simulated user, not human or real-corpus evidence")
    directory = resume or new_run(output, "interactive_compare")
    if resume:
        if json.loads((directory / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("source, prompts, provider, or configuration changed")
    else:
        write_json(directory / "manifest.json", manifest)
        for key, case in cases.items():
            write_json(directory / key / "public_input.json", public_input(case))
            write_json(directory / key / "private_evaluation_setup.json",
                       {name: case[name] for name in
                        ("expected_question_kind", "answer_fact", "reference_relations", "hidden_scenarios")})
    keys = sorted(cases)
    for repetition in range(1, repetitions + 1):
        for case_index, key in enumerate(keys):
            methods = list(METHODS)
            if (repetition + case_index) % 2:
                methods.reverse()
            for method in methods:
                arm = directory / key / f"repeat_{repetition:02d}" / method
                if (arm / "row.json").exists():
                    continue
                start = time.perf_counter()
                failures = []
                for retry in range(1, 4):
                    traced = RecordingProvider(provider, arm / f"attempt_{retry:02d}")
                    try:
                        result = run_interaction(traced, cases[key], method, question_reviewer)
                        evaluation = evaluate_interaction(result, cases[key])
                        write_json(arm / "result.json", result)
                        write_json(arm / "evaluation.json", evaluation)
                        write_json(arm / "intent_audit.json", build_intent_audit(result, cases[key]))
                        row = {"case_id": key, "repeat": repetition, "method": method,
                               "status": result["status"], "question_count": result["question_count"],
                               "question_kind": result["first_question_kind"],
                               "question_policy_correct": evaluation["question_policy_correct"],
                               "question_review_status": evaluation["question_review_status"],
                               "question_kind_match": evaluation["question_kind_match"],
                               "behavior_equivalent": evaluation["behavior_equivalent"],
                               "relation_exact": evaluation["relation_exact"],
                               "end_to_end_success": evaluation["end_to_end_success"],
                               "attempt": retry, "transport_failures": len(failures),
                               **result["usage"]}
                        break
                    except Exception as exc:
                        failure = {"attempt": retry, "type": type(exc).__name__,
                                   "message": str(exc), "calls_started": traced.calls}
                        failures.append(failure)
                        write_json(arm / f"attempt_{retry:02d}" / "failure.json", failure)
                        if str(exc) != TRANSPORT_ERROR or retry == 3:
                            row = {"case_id": key, "repeat": repetition, "method": method,
                                   "status": "error", "error_type": type(exc).__name__,
                                   "error": str(exc), "attempt": retry,
                                   "transport_failures": len(failures)}
                            break
                row["seconds"] = round(time.perf_counter() - start, 3)
                write_json(arm / "row.json", row)
                rows = [json.loads(path.read_text(encoding="utf-8"))
                        for path in sorted(directory.glob("*/repeat_*/*/row.json"))]
                write_json(directory / "summary.json", rows)
                print(f"{key} repeat={repetition} {method}: {row['status']} "
                      f"success={row.get('end_to_end_success', '?')}", flush=True)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive DCR agent comparison")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).parent / ".env")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--case-ids", nargs="+", help="Run only these authored case IDs")
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    print(run_experiment(provider, args.output, args.repetitions, args.resume,
                         args.case_ids).resolve())


if __name__ == "__main__":
    main()
