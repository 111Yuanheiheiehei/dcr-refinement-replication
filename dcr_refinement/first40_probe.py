"""Screen dataset IDs 000-039 and probe supported local DCR clauses.

This is not a live-change or clarification-after-answer experiment. Reference
relations and reference-derived scenarios are withheld from first-turn inputs.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_experiment import score
from .agent_real_repeated import build_screened_cases
from .agent_workflow import public_input, run_case
from .curated_000_046 import build_curated_cases
from .dataset import discover
from .deepseek import DeepSeekProvider
from .interactive_experiment import RecordingProvider, run_single
from .model import from_dict
from .runner import new_run, source_hashes, write_json


ROOT = Path(__file__).parent
METHODS = ("single", "three_role")


def prepare(data_root: Path) -> tuple[dict, list[dict]]:
    inventory = {item.id[:3]: item for item in discover(data_root)
                 if item.id[:3].isdigit() and int(item.id[:3]) < 40}
    curated, curated_screening = build_curated_cases(data_root)
    screened, _ = build_screened_cases(data_root)
    cases = {key: value for key, value in curated.items() if key in inventory}
    cases.update({key: value for key, value in screened.items() if key in inventory})
    decisions = {row["case_id"][:3]: row for row in curated_screening
                 if row["case_id"][:3] in inventory}
    screening = []
    for key, item in sorted(inventory.items()):
        if key in cases:
            protocol = "local_projection" if key in curated else "withheld_edge_full_context"
            screening.append({"id": key, "source_id": item.id, "decision": "run_local_clause",
                              "protocol": protocol,
                              "quality_status": cases[key].get("quality_status", "previously_screened"),
                              "caveat": (cases[key].get("provenance") or {}).get("limitations",
                                         "Only one previously screened local relation; not full text/graph agreement")})
        else:
            screening.append({"id": key, "source_id": item.id,
                              "decision": "exclude_unsupported_or_unadjudicated",
                              "reason": decisions.get(key, {}).get("reason", "no vetted local clause")})
    if len(inventory) != 32 or len(cases) != 16 or len(screening) != 32:
        raise ValueError("000-039 inventory or screening changed; inspect before running")
    return cases, screening


def first_turn(case: dict) -> dict:
    """Do not leak target-derived scenarios into the model's first request."""
    public = public_input(case)
    return public_input({**public, "preserved_scenarios": [], "acceptance_scenarios": []})


def evaluate(result: dict, reference_case: dict) -> dict:
    scored = score(result["model"], reference_case)
    target = set(from_dict({**reference_case["model"],
                            "constraints": reference_case["reference_relations"]}).relations)
    actual = set(from_dict(result["model"]).relations)
    exact = actual == target
    return {"status": result["status"], "relation_exact": exact,
            "hidden_pass": scored["hidden_pass"], "hidden_total": scored["hidden_total"],
            "relation_f1": scored["relation_f1"],
            "success": result["status"] == "applied" and exact and
                       scored["hidden_pass"] == scored["hidden_total"],
            "question": result.get("question"), "question_kind": result.get("question_kind"),
            "usage": result["usage"]}


def run_probe(provider, data_root: Path, output: Path, resume: Path | None = None,
              case_ids: list[str] | None = None) -> Path:
    cases, screening = prepare(data_root)
    selected = case_ids or sorted(cases)
    if len(set(selected)) != len(selected) or set(selected) - set(cases):
        raise ValueError("select unique supported case IDs")
    prompts = sorted((ROOT / "prompts").glob("*.txt"))
    manifest = {"scope": "000-039 dataset: screened local clauses only, not full graph or user clarification",
                "inventory_count": len(screening), "eligible_count": len(cases),
                "case_ids": sorted(cases), "methods": list(METHODS),
                "model": getattr(provider, "model", type(provider).__name__),
                "repetitions": 1, "answer_policy": "no simulated or real answer; needs_user remains deferred",
                "first_turn": "reference relations, hidden tests and reference-derived public scenarios withheld",
                "source_hashes": source_hashes(),
                "prompt_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prompts}}
    directory = resume or new_run(output, "first40_local_probe")
    if resume:
        if json.loads((directory / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("cannot resume: data, code, prompts or model changed")
    else:
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "screening.json", screening)
        for key, case in cases.items():
            write_json(directory / key / "public_input.json", first_turn(case))
            write_json(directory / key / "private_evaluation.json", {
                "reference_relations": case["reference_relations"],
                "hidden_scenarios": case["hidden_scenarios"],
                "provenance": case["provenance"]})
    for key in selected:
        for method in METHODS:
            arm = directory / key / method
            if (arm / "row.json").exists():
                continue
            recorder = RecordingProvider(provider, arm)
            started = time.perf_counter()
            try:
                public = first_turn(cases[key])
                result = (run_single(recorder, public) if method == "single" else
                          run_case(recorder, public, max_revisions=1,
                                   grounded_relation_hints=True, behavioral_templates=True,
                                   review_questions=True))
                write_json(arm / "result.json", result)
                row = {"case_id": key, "method": method, **evaluate(result, cases[key])}
            except Exception as exc:
                row = {"case_id": key, "method": method, "status": "error",
                       "error_type": type(exc).__name__, "error": str(exc),
                       "calls_started": recorder.calls}
            row["seconds"] = round(time.perf_counter() - started, 3)
            write_json(arm / "row.json", row)
            rows = [json.loads(p.read_text(encoding="utf-8"))
                    for p in sorted(directory.glob("*/?*/row.json"))]
            write_json(directory / "summary.json", rows)
            print(f"{key} {method}: {row['status']} success={row.get('success', '?')}", flush=True)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen and probe DCR dataset IDs 000-039")
    parser.add_argument("--data", type=Path, default=Path("data/normal"))
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--case-ids", nargs="+")
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    print(run_probe(provider, args.data, args.output, args.resume, args.case_ids).resolve())


if __name__ == "__main__":
    main()
