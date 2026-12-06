"""One-shot graph prompt vs equally interactive single/three-role development arms."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_workflow import public_input
from .clarification import difference
from .deepseek import DeepSeekProvider
from .interactive_experiment import (RecordingProvider, TRANSPORT_ERROR,
                                     evaluate_interaction, run_interaction)
from .model import behavior_blockers, from_dict
from .refinement import check_confirmed_scenarios
from .runner import new_run, source_hashes, write_json
from .simulated_review_cases import CASES


ROOT = Path(__file__).parent
METHODS = ("direct_prompt", "single", "three_role")


def run_direct_prompt(provider, case: dict) -> dict:
    public = public_input(case)
    instructions = ((ROOT / "prompts" / "semantics.txt").read_text(encoding="utf-8") +
                    "\n" + (ROOT / "prompts" / "direct_prompt_graph.txt").read_text(encoding="utf-8"))
    response = provider.call({"stage": "direct_prompt_graph", "instructions": instructions,
                              "case": public})
    usage = {key: (response.get("usage") or {}).get(key) or 0
             for key in ("input_tokens", "output_tokens")}
    usage["calls"] = 1
    return {"status": "generated" if isinstance(response.get("model"), dict) else "invalid",
            "model": response.get("model"), "response": response, "usage": usage,
            "question_count": 0, "answered": False}


def evaluate_output(result: dict, case: dict) -> dict:
    """Apply the same offline graph criterion to all three submitted outputs."""
    submitted = result["status"] in {"generated", "applied"}
    evaluation = {"graph_valid": False, "public_contract_pass": False,
                  "behavior_equivalent": False, "relation_exact": False,
                  "submitted_correct": False, "comparison_status": "not_evaluated",
                  "reason": None}
    if not isinstance(result.get("model"), dict):
        evaluation["reason"] = "no complete model returned"
        return evaluation
    try:
        candidate = from_dict(result["model"])
        gold = from_dict({**case["model"], "constraints": case["reference_relations"]})
        if behavior_blockers(candidate):
            raise ValueError("unsupported or incomplete DCR graph: " +
                             "; ".join(behavior_blockers(candidate)))
        if {event.id for event in candidate.events} != {event.id for event in gold.events}:
            raise ValueError("event IDs differ from the reference")
        evaluation["graph_valid"] = True
        protected = from_dict({**case["model"],
                               "constraints": case["protected_relations"]}).relations
        if not set(protected).issubset(candidate.relations):
            raise ValueError("protected relations were removed")
        check_confirmed_scenarios(candidate, case["preserved_scenarios"] +
                                  case["acceptance_scenarios"])
        evaluation["public_contract_pass"] = True
        comparison = difference(candidate, gold, 1000)
        evaluation["comparison_status"] = comparison["status"]
        evaluation["comparison"] = comparison
        evaluation["behavior_equivalent"] = comparison["status"] == "equivalent"
        evaluation["relation_exact"] = candidate.relations == gold.relations
        evaluation["submitted_correct"] = (submitted and
                                            evaluation["behavior_equivalent"])
    except (KeyError, TypeError, ValueError) as exc:
        evaluation["reason"] = str(exc)
    return evaluation


def manifest(provider, cases: dict, repetitions: int, question_policy: str = "answer_after_any_question") -> dict:
    prompt_dir = ROOT / "prompts"
    prompts = sorted(prompt_dir.glob("agent_*.txt")) + [
        prompt_dir / "semantics.txt", prompt_dir / "direct_prompt_graph.txt"]
    return {"scope": "authored synthetic cases; simulated answers; not independent human adjudication",
            "methods": list(METHODS), "case_ids": sorted(cases),
            "categories": {key: cases[key]["category"] for key in cases},
            "repetitions": repetitions, "model": getattr(provider, "model", type(provider).__name__),
            "prompt_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prompts},
            "source_hashes": source_hashes(),
            "direct_policy": "one prompt, full graph, no question and no feedback",
            "interactive_policy": "same public input, question permission, verifier and predeclared simulated answer for single and three-role",
            "question_policy": question_policy}


def run_experiment(provider, output: Path, cases: dict = CASES,
                   repetitions: int = 2, resume: Path | None = None,
                   question_reviewer=None,
                   question_policy: str = "answer_after_any_question") -> Path:
    if not 1 <= repetitions <= 5:
        raise ValueError("repetitions must be 1..5")
    meta = manifest(provider, cases, repetitions, question_policy)
    directory = resume or new_run(output, "three_arm_prompt")
    if resume:
        if json.loads((directory / "manifest.json").read_text(encoding="utf-8")) != meta:
            raise ValueError("cannot resume after inputs, code, prompts, or model changed")
    else:
        write_json(directory / "manifest.json", meta)
        for key, case in cases.items():
            write_json(directory / key / "public_input.json", public_input(case))
            write_json(directory / key / "private_evaluation.json", {
                field: case[field] for field in ("reference_relations", "hidden_scenarios",
                                                "answer_fact", "expected_question_kind")})
    for repeat in range(1, repetitions + 1):
        for index, key in enumerate(sorted(cases)):
            for method in METHODS[(index + repeat) % 3:] + METHODS[:(index + repeat) % 3]:
                arm = directory / key / f"repeat_{repeat:02d}" / method
                if (arm / "row.json").exists():
                    continue
                start = time.perf_counter()
                row = None
                for attempt in range(1, 4):
                    recorder = RecordingProvider(provider, arm / f"attempt_{attempt:02d}")
                    try:
                        result = (run_direct_prompt(recorder, cases[key]) if method == "direct_prompt"
                                  else run_interaction(recorder, cases[key], method,
                                                       question_reviewer=question_reviewer or
                                                       (lambda _public, _question, _kind: True)))
                        evaluation = evaluate_output(result, cases[key])
                        if method != "direct_prompt":
                            evaluation["question_policy_correct"] = evaluate_interaction(
                                result, cases[key])["question_policy_correct"]
                        write_json(arm / "result.json", result)
                        write_json(arm / "evaluation.json", evaluation)
                        row = {"case_id": key, "category": cases[key]["category"],
                               "repeat": repeat, "method": method, "status": result["status"],
                               "question_count": result["question_count"],
                               "answered": result["answered"],
                               "question_approved": result.get("question_approved"),
                               "question_policy_correct": evaluation.get("question_policy_correct"),
                               **{k: evaluation[k] for k in ("graph_valid", "public_contract_pass",
                                                            "behavior_equivalent", "relation_exact",
                                                            "submitted_correct", "comparison_status")},
                               **result["usage"], "attempt": attempt,
                               "transport_failures": attempt - 1}
                        break
                    except Exception as exc:
                        write_json(arm / f"attempt_{attempt:02d}" / "failure.json",
                                   {"type": type(exc).__name__, "message": str(exc),
                                    "calls_started": recorder.calls})
                        if str(exc) != TRANSPORT_ERROR or attempt == 3:
                            row = {"case_id": key, "category": cases[key]["category"],
                                   "repeat": repeat, "method": method, "status": "error",
                                   "error_type": type(exc).__name__, "error": str(exc),
                                   "attempt": attempt, "calls_started": recorder.calls,
                                   "transport_failures": (attempt if str(exc) == TRANSPORT_ERROR
                                                          else attempt - 1)}
                            break
                row["seconds"] = round(time.perf_counter() - start, 3)
                write_json(arm / "row.json", row)
                rows = [json.loads(p.read_text(encoding="utf-8"))
                        for p in sorted(directory.glob("*/repeat_*/*/row.json"))]
                write_json(directory / "summary.json", rows)
                print(f"{key} repeat={repeat} {method}: {row['status']} "
                      f"correct={row.get('submitted_correct', '?')}", flush=True)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": "deepseek-flash", "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    print(run_experiment(provider, args.output, repetitions=args.repetitions,
                         resume=args.resume).resolve())


if __name__ == "__main__":
    main()
