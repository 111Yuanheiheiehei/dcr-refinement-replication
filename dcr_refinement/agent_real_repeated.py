"""Repeat a fixed local-edge restoration protocol on screened dataset pairs."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_comparison import run_direct
from .agent_experiment import score
from .agent_real_case import build_case as build_037
from .agent_workflow import public_input, run_case
from .dataset import discover, load_model, reference_path, sha256
from .deepseek import DeepSeekProvider
from .engine import Engine
from .model import Relation, from_dict
from .runner import new_run, source_hashes, write_json


PROMPTS = Path(__file__).parent / "prompts"
METHODS = ("direct_1", "direct_3", "three_role")
SPECS = {
    "034": {
        "quotes": ("The process starts with the user performing two activities: Start1 and pre-condition1.",
                   "In the first path, the user performs Condition1, followed by Milestone1."),
        "relation": Relation("condition", "Activity0", "Activity2"),
        "positive": ["Activity0", "Activity2"],
        "negative": ["Activity2"],
        "hidden": [["Activity4", "Activity2"], ["Activity0", "Activity1", "Activity2"]],
    },
    "038": {
        "quotes": ("the CRS checks the defect and hands out a repair cost calculation back.",),
        "relation": Relation("condition", "Activity1_1", "Activity2"),
        "positive": ["Activity1", "Activity1_1", "Activity2"],
        "negative": ["Activity1", "Activity2"],
        "hidden": [["Activity2"], ["Activity1", "Activity1_1", "Activity2"]],
    },
    "054": {
        "quotes": ("The process starts with the Sales and IT A roles collecting documents. Then, IT A performs an unusual property check.",),
        "relation": Relation("condition", "Activity 0 CFIR I0", "Activity 1 CFIR I0"),
        "positive": ["Activity 0 CFIR I0", "Activity 1 CFIR I0"],
        "negative": ["Activity 1 CFIR I0"],
        "hidden": [["Activity 8 CFIR I0", "Activity 1 CFIR I0"],
                   ["Activity 0 CFIR I0", "Activity 1 CFIR I0"]],
    },
}


def build_screened_cases(data_root: Path) -> tuple[dict, list[dict]]:
    inventory = discover(data_root)
    cases = {"037": build_037(data_root)}
    screening = [{"case_id": "037", "decision": "include_local_clause_only",
                  "evidence": "Sending the goods inhibits cancelling an order",
                  "relation": "exclude(Activity3, Activity4)",
                  "caveat": "full text/graph agreement not established"}]
    for prefix, spec in SPECS.items():
        matches = [item for item in inventory if item.id.startswith(prefix + "_")]
        if len(matches) != 1 or matches[0].issues:
            raise ValueError(f"{prefix}: expected one unambiguous text/model pair")
        item = matches[0]
        text = item.text.read_text(encoding="utf-8-sig")
        if any(quote not in text for quote in spec["quotes"]):
            raise ValueError(f"{prefix}: selected literal evidence missing")
        model_file = reference_path(item)
        reference = load_model(model_file)
        relation = spec["relation"]
        if relation not in reference.relations:
            raise ValueError(f"{prefix}: selected relation missing")
        initial = from_dict(reference.to_dict())
        initial.relations.remove(relation)
        positive = spec["positive"]
        negative = spec["negative"]
        if not Engine(reference).replay(positive)["executable"] or Engine(reference).replay(negative)["executable"]:
            raise ValueError(f"{prefix}: selected rule does not have expected behavior")
        if not Engine(initial).replay(negative)["executable"]:
            raise ValueError(f"{prefix}: withholding edge does not expose the error")
        scenarios = [{"id": "hidden_negative_1", "trace": negative, "executable": False},
                     {"id": "hidden_negative_2", "trace": spec["hidden"][0], "executable": False},
                     {"id": "hidden_positive", "trace": spec["hidden"][1], "executable": True}]
        case = {"model": initial.to_dict(), "requirement": " ".join(spec["quotes"]),
                "selected_events": [relation.source, relation.target], "confirmed_facts": [],
                "protected_relations": initial.to_dict()["constraints"],
                "preserved_scenarios": [{"id": "positive", "trace": positive, "executable": True}],
                "acceptance_scenarios": [{"id": "negative", "trace": negative, "executable": False}],
                "hidden_scenarios": scenarios, "reference_relations": reference.to_dict()["constraints"],
                "provenance": {"case_id": item.id, "text_path": str(item.text.resolve()),
                               "text_sha256": sha256(item.text), "model_path": str(model_file.resolve()),
                               "model_sha256": sha256(model_file),
                               "withheld_relation": {"type": relation.type, "sourceId": relation.source,
                                                     "targetId": relation.target}}}
        public_input(case)
        if score(reference.to_dict(), case)["hidden_pass"] != len(scenarios):
            raise ValueError(f"{prefix}: reference fails a hidden scenario")
        for graph in (initial, reference):
            exploration = Engine(graph).explore(1000)
            if not exploration["complete"] or exploration["deadlocks"] or exploration["unfinishable_states"]:
                raise ValueError(f"{prefix}: graph fails bounded behavior check")
        cases[prefix] = case
        screening.append({"case_id": prefix, "decision": "include_local_clause_only",
                          "evidence": list(spec["quotes"]),
                          "relation": f"{relation.type}({relation.source}, {relation.target})",
                          "caveat": "full text/graph agreement not established"})
    screening.extend([
        {"case_id": "013", "decision": "exclude", "reason": "main model cannot be parsed as a constraint list"},
        {"case_id": "034/038/054", "decision": "exclude_whole_pair_gold",
         "reason": "only the selected clause and edge were adjudicated; other text/graph rules may diverge"},
    ])
    return cases, screening


def _prompt_hashes() -> dict:
    paths = sorted(PROMPTS.glob("agent_*.txt")) + [PROMPTS / "semantics.txt"]
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def run_repeated(provider, data_root: Path, output: Path, repetitions: int = 3,
                 resume: Path | None = None) -> Path:
    if not 1 <= repetitions <= 10:
        raise ValueError("repetitions must be 1..10")
    cases, screening = build_screened_cases(data_root)
    case_ids = sorted(cases)
    manifest = {"case_ids": case_ids, "methods": list(METHODS), "repetitions": repetitions,
                "scope": "local edge restoration on original text/XML pairs; not whole-pair gold or live change",
                "prompt_hashes": _prompt_hashes(), "source_hashes": source_hashes(),
                "provenance": {key: cases[key]["provenance"] for key in case_ids},
                "provider": type(provider).__name__,
                "fairness": "same public input and gate; direct_1 one call, direct_3 three calls, three_role up to five calls"}
    directory = resume or new_run(output, "real_repeat")
    if resume:
        saved = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if saved != manifest:
            raise ValueError("source, prompt, configuration, or selected cases changed since run started")
    else:
        write_json(directory / "manifest.json", manifest)
        write_json(directory / "screening.json", screening)
        for key in case_ids:
            write_json(directory / key / "public_input.json", public_input(cases[key]))
            write_json(directory / key / "private_evaluation_setup.json",
                       {name: cases[key][name] for name in ("hidden_scenarios", "reference_relations", "provenance")})
    for repetition in range(1, repetitions + 1):
        for case_index, key in enumerate(case_ids):
            case = cases[key]
            public = public_input(case)
            before = score(public["model"], case)
            order = METHODS[(repetition + case_index - 1) % len(METHODS):] + METHODS[:(repetition + case_index - 1) % len(METHODS)]
            for method in order:
                arm = directory / key / f"repeat_{repetition:02d}" / method
                if (arm / "row.json").exists():
                    continue
                start = time.perf_counter()
                try:
                    result = run_case(provider, public, max_revisions=1) if method == "three_role" else (
                        run_direct(provider, public, 1 if method == "direct_1" else 3))
                    after = score(result["model"], case)
                    write_json(arm / "result.json", result)
                    write_json(arm / "evaluation.json", after)
                    row = {"case_id": key, "repeat": repetition, "method": method,
                           "status": result["status"], "before": before["hidden_pass"],
                           "after": after["hidden_pass"], "total": after["hidden_total"],
                           "relation_f1": after["relation_f1"], "calls": result["usage"]["calls"],
                           "input_tokens": result["usage"]["input_tokens"],
                           "output_tokens": result["usage"]["output_tokens"],
                           "seconds": round(time.perf_counter() - start, 3)}
                except Exception as exc:
                    row = {"case_id": key, "repeat": repetition, "method": method,
                           "status": "error", "error_type": type(exc).__name__,
                           "error": str(exc), "seconds": round(time.perf_counter() - start, 3)}
                write_json(arm / "row.json", row)
                rows = [json.loads(path.read_text(encoding="utf-8"))
                        for path in sorted(directory.glob("*/repeat_*/*/row.json"))]
                write_json(directory / "summary.json", rows)
                print(f"{key} repeat={repetition} {method}: {row['status']} "
                      f"{row.get('after', '?')}/{row.get('total', '?')}", flush=True)
    return directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Repeated screened real DCR edge restoration")
    parser.add_argument("--data", type=Path, default=Path("data/normal"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).parent / ".env")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    print(run_repeated(provider, args.data, args.output, args.repetitions, args.resume).resolve())


if __name__ == "__main__":
    main()
