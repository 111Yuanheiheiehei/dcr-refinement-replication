"""Run a small, auditable three-role pilot with held-out behavior checks."""

import argparse
import copy
import json
import time
from pathlib import Path

from .agent_cases import CASES
from .agent_workflow import public_input, run_case
from .deepseek import DeepSeekProvider
from .engine import Engine
from .model import from_dict, normalize_relations
from .runner import new_run, source_hashes, write_json


def score(model: dict, case: dict) -> dict:
    engine = Engine(from_dict(model))
    tests = []
    for expected in case["hidden_scenarios"]:
        actual = engine.replay(expected["trace"])
        passed = actual["executable"] == expected["executable"]
        if passed and "accepting" in expected:
            passed = actual["accepting"] == expected["accepting"]
        if passed and "blocked_index" in expected:
            passed = actual["blocked_index"] == expected["blocked_index"]
        tests.append({"id": expected["id"], "pass": passed,
                      "expected": expected, "actual": actual})
    predicted = set(from_dict(model).relations)
    gold = set(normalize_relations(case["reference_relations"]))
    tp = len(predicted & gold)
    precision = tp / len(predicted) if predicted else float(not gold)
    recall = tp / len(gold) if gold else float(not predicted)
    return {"hidden_pass": sum(test["pass"] for test in tests), "hidden_total": len(tests),
            "tests": tests, "relation_precision": precision, "relation_recall": recall,
            "relation_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "reference_note": "One authored reference; alternative valid models may exist."}


def run_pilot(provider, case_ids: list[str], output: Path, max_revisions: int = 1) -> Path:
    if not case_ids or len(set(case_ids)) != len(case_ids) or set(case_ids) - CASES.keys():
        raise ValueError("select known unique case IDs")
    directory = new_run(output, "agent_pilot")
    write_json(directory / "manifest.json", {"case_ids": case_ids, "source_hashes": source_hashes(),
              "max_revisions": max_revisions, "scope": "authored flat DCR development cases; not dataset generalization",
              "provider": type(provider).__name__})
    rows = []
    for ident in case_ids:
        case = copy.deepcopy(CASES[ident])
        case_dir = directory / ident
        case_dir.mkdir()
        public = public_input(case)
        write_json(case_dir / "public_input.json", public)
        before = score(public["model"], case)
        write_json(case_dir / "before.json", before)
        tick = time.perf_counter()
        try:
            result = run_case(provider, public, max_revisions=max_revisions)
            write_json(case_dir / "result.json", result)
            after = score(result["model"], case)
            write_json(case_dir / "held_out_evaluation.json", after)
            row = {"case_id": ident, "status": result["status"], "before": before["hidden_pass"],
                   "after": after["hidden_pass"], "total": after["hidden_total"],
                   "relation_f1": after["relation_f1"], "calls": result["usage"]["calls"],
                   "input_tokens": result["usage"]["input_tokens"],
                   "output_tokens": result["usage"]["output_tokens"]}
        except Exception as exc:
            write_json(case_dir / "error.json", {"type": type(exc).__name__, "message": str(exc)})
            row = {"case_id": ident, "status": "error", "error_type": type(exc).__name__}
        row["seconds"] = round(time.perf_counter() - tick, 3)
        rows.append(row)
        write_json(directory / "summary.json", rows)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Three-role DCR micro-pilot")
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).parent / ".env")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--max-revisions", type=int, default=1)
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    directory = run_pilot(provider, args.cases, args.output, args.max_revisions)
    print(directory.resolve())
    print(json.dumps(json.loads((directory / "summary.json").read_text(encoding="utf-8")),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
