"""Build a compact, source-grounded explanation from a recorded interaction."""


def build_intent_audit(result: dict, case: dict) -> dict:
    phases = []
    for number, phase in enumerate(result["phases"], 1):
        transcript = phase.get("transcript", [])
        first_request = transcript[0]["request"] if transcript else {}
        options = first_request.get("behavioral_options") or {}
        intent_entries = [entry for entry in transcript if entry.get("role") == "intent"]
        edits = [entry for entry in transcript if entry.get("role") == "edit"]
        reviews = [entry for entry in transcript if entry.get("role") == "review"]
        question_reviews = [entry for entry in transcript if entry.get("role") == "question_review"]
        intent_records = []
        for item in intent_entries:
            response = item["response"]
            record = response.get("decision_record")
            unaddressed = []
            if isinstance(record, dict) and response.get("status") == "needs_user":
                open_options = {option["name"] for option in record["option_assessments"]
                                if option["judgment"] != "excluded"}
                unaddressed = sorted(open_options - set(record["question_targets"]))
            intent_records.append({"status": response.get("status"),
                                   "goal": response.get("goal"),
                                   "evidence": response.get("evidence"),
                                   "decision_record": record,
                                   "unaddressed_open_options": unaddressed,
                                   "proposed_question": response.get("question")})
        patches = []
        for index, item in enumerate(edits):
            tool = (reviews[index]["request"].get("tool_result", {})
                    if index < len(reviews) else {})
            patches.append({"operations": (item["response"].get("patch") or {}).get("operations"),
                            "tool_status": tool.get("status"),
                            "tool_reason": tool.get("reason")})
        phases.append({
            "phase": number,
            "status": phase["status"],
            "candidate_checks": options.get("branch_checks", []),
            "verification_mode": options.get("verification_mode", "none"),
            "verification_ms": options.get("verification_ms"),
            "candidate_meanings": [{"name": item["name"], "meaning": item["meaning"]}
                                   for item in options.get("options", [])],
            "behavioral_witnesses": [item for item in options.get("pairwise_contrasts", [])
                                     if item["status"] == "different"],
            "intent": intent_records,
            "question_review": [{"decision": item["response"].get("decision"),
                                 "reason": item["response"].get("reason"),
                                 "revised_question": item["response"].get("question")}
                                for item in question_reviews],
            "user_facing_question": phase.get("question"),
            "patches": patches,
            "review_decisions": [item["response"].get("decision") for item in reviews],
        })
    return {"case_id": case.get("id"), "requirement": case["requirement"],
            "selected_events": case["selected_events"],
            "answer_source": "simulated fixture" if result["answered"] else "none",
            "confirmed_answer": case.get("answer_fact") if result["answered"] else None,
            "question_approved": result.get("question_approved"),
            "final_status": result["status"], "phases": phases}
