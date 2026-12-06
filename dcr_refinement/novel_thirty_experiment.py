"""Frozen synthetic-suite comparison and clear-case local-edit ablation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_workflow import public_input
from .deepseek import DeepSeekProvider
from .interactive_experiment import RecordingProvider, run_single
from .novel_thirty_cases import CASES, validate_cases
from .runner import new_run, source_hashes, write_json
from .three_arm_prompt_experiment import evaluate_output, run_direct_prompt, run_experiment


ROOT = Path(__file__).parent
QUESTION_POLICY = "predeclared_entity_and_behavior_lexical_gate_v1; conservative proxy, not human semantic review"
FOCUS = {case["model"]["title"]: case for case in CASES.values()}
CONTRAST = {
    "obligation": ("every", "each", "must", "require", "mandatory", "obligation", "even if", "regardless"),
    "restriction": ("block", "stop", "ban", "prohibit", "forbid", "prevent", "pause", "suspend", "cannot", "not allowed", "advisory", "warning", "caution"),
    "conflict": ("override", "exception", "waive", "exempt", "still", "allow", "permit", "keep", "retain", "mandatory", "rule"),
}


def question_review(public: dict, question: str, kind: str | None) -> bool:
    """Withhold the synthetic answer unless the question targets the case issue.

    This lexical gate is intentionally conservative and is only a reproducible
    proxy for later blinded human judgment of semantic question quality.
    """
    case = FOCUS[public["model"]["title"]]
    if case["expected_question_kind"] is None or kind != case["expected_question_kind"]:
        return False
    text = " ".join(question.lower().split())
    first, second, _ = case["question_focus"]
    if first not in text or second not in text:
        return False
    return any(word in text for word in CONTRAST[kind]) and (
        "?" in text or text.startswith(("whether", "should", "must", "is ", "are ", "can ", "does ", "do "))
    )


def run_ablation(provider, output: Path, repetitions: int = 2,
                 resume: Path | None = None) -> Path:
    """Same clear cases; local arms share first request, only verifier differs."""
    cases = {key: case for key, case in CASES.items() if case["category"] == "clear"}
    methods = ("direct", "local_edit", "local_edit_verified")
    meta = {"scope": "10 newly authored synthetic clear cases; 2 repeats; development-independent only in code/prompt sense",
            "cases": sorted(cases), "methods": list(methods), "repetitions": repetitions,
            "model": getattr(provider, "model", type(provider).__name__),
            "source_hashes": source_hashes(),
            "prompt_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (ROOT / "prompts").glob("*.txt")},
            "policy": "direct full graph one call; local edit one patch without semantic verification; same local prompt with up to 3 tool-feedback calls",
            "score": "offline finite-trace behavioral equivalence; gold never passed to generation"}
    directory = resume or new_run(output, "novel_ablation")
    if resume:
        if json.loads((directory / "manifest.json").read_text(encoding="utf-8")) != meta:
            raise ValueError("cannot resume after inputs or source changed")
    else:
        write_json(directory / "manifest.json", meta)
        for key, case in cases.items():
            write_json(directory / key / "public_input.json", public_input(case))
            write_json(directory / key / "private_evaluation.json", {
                "reference_relations": case["reference_relations"],
                "hidden_scenarios": case["hidden_scenarios"]})
    for repeat in range(1, repetitions + 1):
        for index, (key, case) in enumerate(sorted(cases.items())):
            ordered = methods[(index + repeat) % 3:] + methods[:(index + repeat) % 3]
            for method in ordered:
                arm = directory / key / f"repeat_{repeat:02d}" / method
                if (arm / "row.json").exists():
                    continue
                recorder = RecordingProvider(provider, arm)
                start = time.perf_counter()
                try:
                    if method == "direct":
                        result = run_direct_prompt(recorder, case)
                    else:
                        result = run_single(recorder, case,
                                            max_attempts=1 if method == "local_edit" else 3,
                                            allow_questions=False,
                                            verify=method == "local_edit_verified",
                                            behavioral_options=False)
                    evaluation = evaluate_output(result, case)
                    write_json(arm / "result.json", result)
                    write_json(arm / "evaluation.json", evaluation)
                    row = {"case_id": key, "repeat": repeat, "method": method,
                           "status": result["status"],
                           "submitted_correct": evaluation["submitted_correct"],
                           "graph_valid": evaluation["graph_valid"],
                           "behavior_equivalent": evaluation["behavior_equivalent"],
                           "relation_exact": evaluation["relation_exact"],
                           **result["usage"]}
                except Exception as exc:
                    row = {"case_id": key, "repeat": repeat, "method": method,
                           "status": "error", "error_type": type(exc).__name__,
                           "error": str(exc), "calls_started": recorder.calls}
                row["seconds"] = round(time.perf_counter() - start, 3)
                write_json(arm / "row.json", row)
                write_json(directory / "summary.json", [
                    json.loads(p.read_text(encoding="utf-8"))
                    for p in sorted(directory.glob("*/repeat_*/*/row.json"))])
                print(f"ablation {key} repeat={repeat} {method}: {row['status']} "
                      f"correct={row.get('submitted_correct', '?')}", flush=True)
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--comparison-only", action="store_true")
    parser.add_argument("--ablation-only", action="store_true")
    parser.add_argument("--resume-comparison", type=Path)
    parser.add_argument("--resume-ablation", type=Path)
    args = parser.parse_args()
    if args.comparison_only and args.ablation_only:
        parser.error("choose at most one --*-only flag")
    validate_cases()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    if not args.ablation_only:
        print("comparison:", run_experiment(provider, args.output, CASES,
              args.repetitions, args.resume_comparison,
              question_reviewer=question_review, question_policy=QUESTION_POLICY), flush=True)
    if not args.comparison_only:
        print("ablation:", run_ablation(provider, args.output, args.repetitions,
              args.resume_ablation), flush=True)


if __name__ == "__main__":
    main()
