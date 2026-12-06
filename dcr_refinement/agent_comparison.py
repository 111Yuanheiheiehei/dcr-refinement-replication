"""Paired direct-agent and three-role comparison on fixed authored cases."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_cases import CASES
from .agent_experiment import score
from .agent_workflow import public_input, run_case, validate_candidate
from .deepseek import DeepSeekProvider
from .runner import new_run, source_hashes, write_json


METHODS = ("direct_1", "direct_3", "three_role_3")
PROMPTS = Path(__file__).parent / "prompts"
DEVELOPMENT_CASES = frozenset({"document_review", "weather_dispatch", "approval_notice"})


def case_split(ident: str) -> str:
    return "development" if ident in DEVELOPMENT_CASES else "new"


def run_direct(provider, case: dict, calls: int, max_states: int = 1000) -> dict:
    """The same single agent gets one or three attempts and the same tool gate."""
    if calls not in (1, 3):
        raise ValueError("direct baseline supports one or three calls")
    case = public_input(case)
    instructions = (PROMPTS / "semantics.txt").read_text(encoding="utf-8") + "\n" + (
        PROMPTS / "agent_direct.txt").read_text(encoding="utf-8")
    transcript = []
    usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0}
    previous = None
    for round_number in range(1, calls + 1):
        request = {"stage": "direct", "instructions": instructions, "case": case,
                   "round": round_number, "previous": previous}
        response = provider.call(request)
        if not isinstance(response, dict):
            raise ValueError("provider response must be an object")
        candidate = validate_candidate(case, [], response, max_states)
        transcript.append({"request": request, "response": response, "tool_result": candidate})
        usage["calls"] += 1
        tokens = response.get("usage") or {}
        for key in ("input_tokens", "output_tokens"):
            usage[key] += tokens.get(key) or 0
        previous = {"response": response, "tool_result": candidate}
    if candidate["status"] == "verified":
        return {"status": "applied", "model": candidate["model"],
                "tool_result": candidate, "transcript": transcript, "usage": usage}
    return {"status": "rejected", "reason": candidate["reason"],
            "model": case["model"], "transcript": transcript, "usage": usage}


def run_comparison(provider, case_ids: list[str], output: Path) -> Path:
    if not case_ids or len(set(case_ids)) != len(case_ids) or set(case_ids) - CASES.keys():
        raise ValueError("select known unique case IDs")
    directory = new_run(output, "agent_compare")
    prompt_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(PROMPTS.glob("agent_*.txt"))}
    prompt_hashes["semantics.txt"] = hashlib.sha256((PROMPTS / "semantics.txt").read_bytes()).hexdigest()
    write_json(directory / "manifest.json", {"case_ids": case_ids, "methods": METHODS,
              "source_hashes": source_hashes(), "prompt_hashes": prompt_hashes,
              "scope": "paired authored cases; inspect each run report for development/probe status",
              "provider": type(provider).__name__, "max_states": 1000,
              "fairness": "same public input and deterministic gate; direct_1 uses one call, "
                          "direct_3 and three_role_3 use three calls; prompts and roles differ"})
    rows = []
    for case_index, ident in enumerate(case_ids):
        case = CASES[ident]
        case_dir = directory / ident
        case_dir.mkdir()
        public = public_input(case)
        write_json(case_dir / "public_input.json", public)
        before = score(public["model"], case)
        write_json(case_dir / "before.json", before)
        methods = METHODS[case_index % len(METHODS):] + METHODS[:case_index % len(METHODS)]
        for method in methods:
            tick = time.perf_counter()
            try:
                result = run_case(provider, public, max_revisions=0) if method == "three_role_3" else (
                    run_direct(provider, public, 1 if method == "direct_1" else 3))
                write_json(case_dir / f"{method}_result.json", result)
                evaluation = score(result["model"], case)
                write_json(case_dir / f"{method}_evaluation.json", evaluation)
                row = {"case_id": ident, "set": case_split(ident),
                    "method": method, "status": result["status"],
                    "before": before["hidden_pass"], "after": evaluation["hidden_pass"],
                    "total": evaluation["hidden_total"], "relation_f1": evaluation["relation_f1"],
                    "calls": result["usage"]["calls"],
                    "input_tokens": result["usage"]["input_tokens"],
                    "output_tokens": result["usage"]["output_tokens"]}
            except Exception as exc:
                write_json(case_dir / f"{method}_error.json",
                           {"type": type(exc).__name__, "message": str(exc)})
                row = {"case_id": ident, "method": method, "status": "error",
                       "error_type": type(exc).__name__}
            row["seconds"] = round(time.perf_counter() - tick, 3)
            rows.append(row)
            write_json(directory / "summary.json", rows)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="DCR one-agent vs three-role comparison")
    parser.add_argument("--cases", nargs="+", choices=sorted(CASES), default=list(CASES))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).parent / ".env")
    parser.add_argument("--model", default="deepseek-v4-flash")
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    directory = run_comparison(provider, args.cases, args.output)
    print(directory.resolve())
    print(json.dumps(json.loads((directory / "summary.json").read_text(encoding="utf-8")),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
