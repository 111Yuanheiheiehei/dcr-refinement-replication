"""Thirty-case paired development probe: 16 source projections plus 14 authored cases."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .deepseek import DeepSeekProvider
from .first40_probe import METHODS, ROOT, evaluate, first_turn, prepare
from .agent_workflow import run_case
from .interactive_experiment import RecordingProvider, run_single
from .model import from_dict
from .engine import Engine
from .runner import new_run, source_hashes, write_json


SPECS = (
    ("S01", "condition", "Confirm identity", "Release access"),
    ("S02", "condition", "Approve budget", "Place purchase order"),
    ("S03", "condition", "Inspect goods", "Accept delivery"),
    ("S04", "condition", "Review contract", "Sign contract"),
    ("S05", "exclude", "Dispatch parcel", "Cancel shipment"),
    ("S06", "exclude", "Close ticket", "Edit ticket"),
    ("S07", "exclude", "Publish report", "Withdraw draft"),
    ("S08", "exclude", "Pay invoice", "Cancel invoice"),
    ("S09", "response", "Receive complaint", "Send acknowledgment"),
    ("S10", "response", "Detect defect", "Create repair task"),
    ("S11", "response", "Approve leave", "Notify employee"),
    ("S12", "dual_condition", "Verify identity", "Approve request", "Issue credential"),
    ("S13", "dual_condition", "Check inventory", "Confirm payment", "Ship order"),
    ("S14", "dual_condition", "Receive application", "Complete review", "Archive case"),
)


def authored_cases() -> dict:
    cases = {}
    for spec in SPECS:
        ident, kind, *labels = spec
        ids = [f"{ident}_{i}" for i in range(len(labels))]
        events = [{"id": event, "label": label, "roles": []}
                  for event, label in zip(ids, labels)]
        base = {"title": f"Authored development case {ident}", "events": events,
                "constraints": [], "marking": {"executed": [], "included": ids, "pending": []}}
        if kind == "dual_condition":
            a, b, c = ids
            requirement = f"Both {labels[0]} and {labels[1]} must be completed before {labels[2]} may occur."
            relations = [{"type": "condition", "sourceId": a, "targetId": c},
                         {"type": "condition", "sourceId": b, "targetId": c}]
            scenarios = [("missing_first", [b, c], False),
                         ("missing_second", [a, c], False),
                         ("both_done", [a, b, c], True)]
        else:
            a, b = ids
            relations = [{"type": kind, "sourceId": a, "targetId": b}]
            if kind == "condition":
                requirement = f"{labels[1]} may occur only after {labels[0]} has been completed. It is optional, not a required follow-up."
                scenarios = [("too_early", [b], False), ("after_prerequisite", [a, b], True)]
            elif kind == "exclude":
                requirement = f"After {labels[0]} occurs, {labels[1]} is forbidden. Before {labels[0]}, {labels[1]} remains allowed."
                scenarios = [("before_trigger", [b], True), ("after_trigger", [a, b], False)]
            else:
                requirement = f"Whenever {labels[0]} occurs, {labels[1]} becomes a mandatory follow-up even if no other action is planned."
                scenarios = [("unfulfilled_duty", [a], True, False),
                             ("fulfilled_duty", [a, b], True, True)]
        hidden = [{"id": row[0], "trace": row[1], "executable": row[2],
                   **({"accepting": row[3]} if len(row) == 4 else {})} for row in scenarios]
        target = from_dict({**base, "constraints": relations})
        original = Engine(from_dict(base))
        expected = Engine(target)
        if any(expected.replay(row["trace"])["executable"] != row["executable"] or
               ("accepting" in row and expected.replay(row["trace"])["accepting"] != row["accepting"])
               for row in hidden):
            raise ValueError(f"{ident}: target does not satisfy authored tests")
        if not any(original.replay(row["trace"])["executable"] != row["executable"] or
                   ("accepting" in row and original.replay(row["trace"])["accepting"] != row["accepting"])
                   for row in hidden):
            raise ValueError(f"{ident}: tests do not distinguish base and target")
        cases[ident] = {"model": base, "requirement": requirement,
                        "selected_events": ids, "confirmed_facts": [], "protected_relations": [],
                        "preserved_scenarios": [], "acceptance_scenarios": [],
                        "reference_relations": relations, "hidden_scenarios": hidden,
                        "provenance": {"origin": "authored_synthetic", "template": kind}}
    return cases


def run(provider, data_root: Path, output: Path, repetitions: int = 2,
        resume: Path | None = None) -> Path:
    real, screening = prepare(data_root)
    synthetic = authored_cases()
    cases = {**real, **synthetic}
    if len(real) != 16 or len(synthetic) != 14 or len(cases) != 30:
        raise ValueError("expected 16 source projections and 14 authored cases")
    prompts = sorted((ROOT / "prompts").glob("*.txt"))
    manifest = {"scope": "paired development probe: 16 source local projections plus 14 authored synthetic cases; not independent real-world evidence",
                "real_case_ids": sorted(real), "synthetic_case_ids": sorted(synthetic),
                "methods": list(METHODS), "repetitions": repetitions,
                "model": getattr(provider, "model", type(provider).__name__),
                "answer_policy": "no answers; needs_user counts as not submitted",
                "first_turn": "reference relations and hidden/reference-derived scenarios withheld",
                "source_hashes": source_hashes(),
                "prompt_hashes": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in prompts}}
    directory = resume or new_run(output, "sixty_probe")
    if resume:
        if json.loads((directory / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("cannot resume after code, data, model or prompt changes")
    else:
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "screening.json", screening)
        for key, case in cases.items():
            write_json(directory / key / "public_input.json", first_turn(case))
            write_json(directory / key / "private_evaluation.json", {
                "reference_relations": case["reference_relations"],
                "hidden_scenarios": case["hidden_scenarios"],
                "provenance": case["provenance"]})
    for repeat in range(1, repetitions + 1):
        for key, case in sorted(cases.items()):
            for method in METHODS:
                arm = directory / key / f"repeat_{repeat}" / method
                if (arm / "row.json").exists():
                    continue
                recorder = RecordingProvider(provider, arm)
                started = time.perf_counter()
                try:
                    public = first_turn(case)
                    result = (run_single(recorder, public) if method == "single" else
                              run_case(recorder, public, max_revisions=1,
                                       grounded_relation_hints=True, behavioral_templates=True,
                                       review_questions=True))
                    write_json(arm / "result.json", result)
                    row = {"case_id": key, "origin": "real_local" if key in real else "synthetic",
                           "repeat": repeat, "method": method, **evaluate(result, case)}
                except Exception as exc:
                    row = {"case_id": key, "origin": "real_local" if key in real else "synthetic",
                           "repeat": repeat, "method": method, "status": "error",
                           "error_type": type(exc).__name__, "error": str(exc),
                           "calls_started": recorder.calls}
                row["seconds"] = round(time.perf_counter() - started, 3)
                write_json(arm / "row.json", row)
                rows = [json.loads(p.read_text(encoding="utf-8"))
                        for p in sorted(directory.glob("*/repeat_*/*/row.json"))]
                write_json(directory / "summary.json", rows)
                print(f"{repeat} {key} {method}: {row['status']} success={row.get('success', '?')}", flush=True)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="30 cases x 2 repeats per method")
    parser.add_argument("--data", type=Path, default=Path("data/normal"))
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--repetitions", type=int, default=2)
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": "deepseek-flash", "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    print(run(provider, args.data, args.output, args.repetitions, args.resume).resolve())


if __name__ == "__main__":
    main()
