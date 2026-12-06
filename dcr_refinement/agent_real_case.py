"""One curated edge-restoration pilot from an unchanged real DCR XML/text pair."""

import argparse
import hashlib
import json
import time
from pathlib import Path

from .agent_comparison import run_direct
from .agent_experiment import score
from .agent_workflow import public_input, run_case
from .dataset import discover, load_model, reference_path, sha256
from .deepseek import DeepSeekProvider
from .model import Relation, from_dict
from .runner import new_run, source_hashes, write_json


CASE_PREFIX = "037_"
REQUIREMENT = "Sending the goods inhibits cancelling an order"
WITHHELD = Relation("exclude", "Activity3", "Activity4")


def build_case(data_root: Path) -> dict:
    matches = [item for item in discover(data_root) if item.id.startswith(CASE_PREFIX)]
    if len(matches) != 1 or matches[0].issues:
        raise ValueError("expected one unambiguous 037 text/model pair")
    item = matches[0]
    text = item.text.read_text(encoding="utf-8-sig")
    if REQUIREMENT not in text:
        raise ValueError("the explicit change clause is missing from source text")
    reference_file = reference_path(item)
    reference = load_model(reference_file)
    if WITHHELD not in reference.relations:
        raise ValueError("the reference does not contain the expected inhibition relation")
    initial = from_dict(reference.to_dict())
    initial.relations.remove(WITHHELD)
    public = {
        "model": initial.to_dict(), "requirement": REQUIREMENT,
        "selected_events": ["Activity3", "Activity4"], "confirmed_facts": [],
        "protected_relations": initial.to_dict()["constraints"],
        "preserved_scenarios": [{"id": "cancel_before_goods_sent",
                                 "trace": ["Activity1", "Activity4"], "executable": True}],
        "acceptance_scenarios": [{"id": "cannot_cancel_after_goods_sent",
                                  "trace": ["Activity1", "Activity0", "Activity3", "Activity4"],
                                  "executable": False}],
        "hidden_scenarios": [
            {"id": "response_sent_before_goods_does_not_block_cancellation",
             "trace": ["Activity1", "Activity0", "Activity2", "Activity4"], "executable": True},
            {"id": "goods_sent_after_response_blocks_cancellation",
             "trace": ["Activity1", "Activity0", "Activity2", "Activity3", "Activity4"],
             "executable": False},
            {"id": "goods_received_after_sending_still_blocks_cancellation",
             "trace": ["Activity1", "Activity0", "Activity3", "Activity5", "Activity4"],
             "executable": False}],
        "reference_relations": reference.to_dict()["constraints"],
        "provenance": {"case_id": item.id, "text_path": str(item.text.resolve()),
                       "text_sha256": sha256(item.text), "model_path": str(reference_file.resolve()),
                       "model_sha256": sha256(reference_file),
                       "withheld_relation": {"type": WITHHELD.type,
                                             "sourceId": WITHHELD.source,
                                             "targetId": WITHHELD.target}},
    }
    public_input(public)
    gold_score = score(reference.to_dict(), public)
    if gold_score["hidden_pass"] != gold_score["hidden_total"]:
        raise ValueError("reference does not pass the curated hidden scenarios")
    if score(initial.to_dict(), public)["hidden_pass"] == gold_score["hidden_pass"]:
        raise ValueError("hidden scenarios do not distinguish the withheld edge")
    return public


def run_real_pilot(provider, data_root: Path, output: Path) -> Path:
    case = build_case(data_root)
    directory = new_run(output, "real_037")
    prompts = Path(__file__).parent / "prompts"
    prompt_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(prompts.glob("agent_*.txt"))}
    prompt_hashes["semantics.txt"] = hashlib.sha256((prompts / "semantics.txt").read_bytes()).hexdigest()
    write_json(directory / "manifest.json", {"scope": "hand-curated edge restoration, not live process change",
              "provenance": case["provenance"], "prompt_hashes": prompt_hashes,
              "source_hashes": source_hashes(), "provider": type(provider).__name__})
    public = public_input(case)
    write_json(directory / "public_input.json", public)
    before = score(public["model"], case)
    write_json(directory / "before.json", before)
    rows = []
    for method in ("direct_1", "direct_3", "three_role"):
        start = time.perf_counter()
        try:
            result = run_case(provider, public, max_revisions=1) if method == "three_role" else (
                run_direct(provider, public, 1 if method == "direct_1" else 3))
            write_json(directory / f"{method}_result.json", result)
            after = score(result["model"], case)
            write_json(directory / f"{method}_evaluation.json", after)
            rows.append({"method": method, "status": result["status"],
                         "before": before["hidden_pass"], "after": after["hidden_pass"],
                         "total": after["hidden_total"], "relation_f1": after["relation_f1"],
                         "calls": result["usage"]["calls"],
                         "input_tokens": result["usage"]["input_tokens"],
                         "output_tokens": result["usage"]["output_tokens"],
                         "seconds": round(time.perf_counter() - start, 3)})
        except Exception as exc:
            write_json(directory / f"{method}_error.json", {"type": type(exc).__name__,
                       "message": str(exc)})
            rows.append({"method": method, "status": "error", "error_type": type(exc).__name__,
                         "seconds": round(time.perf_counter() - start, 3)})
        write_json(directory / "summary.json", rows)
    write_json(directory / "private_evaluation_setup.json", {"hidden_scenarios": case["hidden_scenarios"],
              "reference_relations": case["reference_relations"], "provenance": case["provenance"]})
    return directory


def run_real_no_feedback(provider, data_root: Path, directory: Path) -> dict:
    """Append one targeted ablation while preserving the original real-case run."""
    case = build_case(data_root)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["provenance"] != case["provenance"]:
        raise ValueError("real source files or selected clause changed")
    prompts = Path(__file__).parent / "prompts"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(prompts.glob("agent_*.txt"))}
    hashes["semantics.txt"] = hashlib.sha256((prompts / "semantics.txt").read_bytes()).hexdigest()
    if hashes != manifest["prompt_hashes"]:
        raise ValueError("prompts changed since the original real-case run")
    public = public_input(case)
    saved = json.loads((directory / "public_input.json").read_text(encoding="utf-8"))
    if public != saved:
        raise ValueError("public input changed since the original real-case run")
    result_path = directory / "no_review_feedback_result.json"
    if result_path.exists():
        raise ValueError("no-feedback result already exists; do not overwrite it")
    result = run_case(provider, public, max_revisions=1,
                      forward_reviewer_feedback=False)
    write_json(result_path, result)
    evaluation = score(result["model"], case)
    write_json(directory / "no_review_feedback_evaluation.json", evaluation)
    row = {"method": "no_review_feedback", "status": result["status"],
           "before": score(public["model"], case)["hidden_pass"],
           "after": evaluation["hidden_pass"], "total": evaluation["hidden_total"],
           "relation_f1": evaluation["relation_f1"], "calls": result["usage"]["calls"],
           "input_tokens": result["usage"]["input_tokens"],
           "output_tokens": result["usage"]["output_tokens"]}
    write_json(directory / "no_feedback_summary.json", row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Curated real DCR case 037 pilot")
    parser.add_argument("--data", type=Path, default=Path("data/normal"))
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--env-file", type=Path, default=Path(__file__).parent / ".env")
    parser.add_argument("--model", default="deepseek-v4-flash")
    parser.add_argument("--append-no-feedback", type=Path,
                        help="append only the no-review-feedback ablation to an existing real-case run")
    args = parser.parse_args()
    provider = DeepSeekProvider({"model": args.model, "max_tokens": 4096,
                                 "thinking": "disabled", "timeout": 90}, args.env_file)
    if args.append_no_feedback:
        print(json.dumps(run_real_no_feedback(provider, args.data, args.append_no_feedback),
                         ensure_ascii=False, indent=2))
    else:
        directory = run_real_pilot(provider, args.data, args.output)
        print(directory.resolve())
        print(json.dumps(json.loads((directory / "summary.json").read_text(encoding="utf-8")),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
