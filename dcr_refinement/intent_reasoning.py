"""Validate concise, externally auditable intent decisions, not hidden CoT."""


JUDGMENTS = {"supported", "possible", "excluded"}


def validate_decision_record(raw: dict, case: dict, options: dict, needs_user: bool) -> dict:
    record = raw.get("decision_record")
    if not isinstance(record, dict):
        raise ValueError("decision_record object required")
    quotes = record.get("evidence_quotes")
    context = "\n".join([case["requirement"], *case["confirmed_facts"]])
    if not isinstance(quotes, list) or not quotes or any(
        not isinstance(quote, str) or not quote.strip() or quote not in context
        for quote in quotes
    ):
        raise ValueError("decision_record needs literal evidence_quotes")
    assessments = record.get("option_assessments")
    known = [item["name"] for item in options.get("options", [])]
    if not isinstance(assessments, list) or len(assessments) != len(known):
        raise ValueError("decision_record must assess each checked option once")
    names = []
    for item in assessments:
        if not isinstance(item, dict) or item.get("judgment") not in JUDGMENTS:
            raise ValueError("invalid option assessment")
        name, evidence = item.get("name"), item.get("evidence_quote")
        if not isinstance(name, str) or not isinstance(evidence, str) or (
                evidence and evidence not in context):
            raise ValueError("option assessment needs a checked name and literal evidence")
        names.append(name)
    if set(names) != set(known) or len(names) != len(set(names)):
        raise ValueError("option assessments must match checked option names")
    targets = record.get("question_targets", [])
    if not isinstance(targets, list) or any(not isinstance(name, str) for name in targets):
        raise ValueError("question_targets must be option names")
    if len(targets) != len(set(targets)) or set(targets) - set(known):
        raise ValueError("question_targets must name distinct checked options")
    if needs_user and len(known) >= 2 and raw.get("question_kind") != "conflict":
        if len(targets) < 2:
            raise ValueError("ambiguous question must target at least two checked options")
        distinct = any(pair["status"] == "different" and
                       {pair["left_option"], pair["right_option"]}.issubset(targets)
                       for pair in options.get("pairwise_contrasts", []))
        if not distinct:
            raise ValueError("question_targets need a verified behavioral difference")
    return {"evidence_quotes": quotes, "option_assessments": assessments,
            "question_targets": targets}
