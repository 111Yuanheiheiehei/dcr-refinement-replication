"""Export first-turn clarification questions for later human review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .novel_thirty_cases import CASES


def export_questions(run: Path, output: Path) -> int:
    rows = []
    for path in sorted(run.glob("*/repeat_*/*/result.json")):
        method = path.parent.name
        if method == "direct_prompt":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        case_id = path.parent.parent.parent.name
        case = CASES[case_id]
        review_id = hashlib.sha256((case_id + path.parent.parent.name + method).encode()).hexdigest()[:12]
        rows.append({"review_id": review_id,
                     "case_id": case_id, "category": case["category"],
                     "repeat": path.parent.parent.name,
                     "method": method, "question": data.get("first_question") or "",
                     "reported_kind": data.get("first_question_kind") or "",
                     "automatic_gate_approved": data.get("question_approved"),
                     "answer_released": data.get("answered", False),
                     "final_status": data.get("status"),
                     "human_hit_key_ambiguity": "",
                     "human_unnecessary_question": "",
                     "human_notes": ""})
    if not rows:
        raise ValueError("run has no completed interactive results")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    blind = []
    for item in rows:
        if not item["question"]:
            continue
        case = CASES[item["case_id"]]
        base = case["model"]
        blind.append({"review_id": item["review_id"],
                      "current_events": "; ".join(e["id"] + "=" + e["label"]
                                                for e in base["events"]),
                      "current_relations": "; ".join(e["type"] + "(" + e["sourceId"] + "," +
                                                     e["targetId"] + ")" for e in base["constraints"]),
                      "new_requirement": case["requirement"],
                      "agent_question": item["question"],
                      "hits_key_ambiguity_yes_no": "",
                      "unnecessary_question_yes_no": "",
                      "reviewer_notes": ""})
    blind.sort(key=lambda item: item["review_id"])
    blind_path = output.with_name("question_blind_review.csv")
    blind_columns = ("review_id", "current_events", "current_relations", "new_requirement",
                     "agent_question", "hits_key_ambiguity_yes_no",
                     "unnecessary_question_yes_no", "reviewer_notes")
    with blind_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=blind_columns)
        writer.writeheader()
        writer.writerows(blind)
    return len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    destination = args.output or args.run / "question_human_audit.csv"
    print(f"exported {export_questions(args.run, destination)} rows to {destination}")
    print(f"blind questions: {destination.with_name('question_blind_review.csv')}")


if __name__ == "__main__":
    main()
