"""Validate editing envelopes and request bounded format-only corrections."""


def response_errors(response: dict, mode: str) -> list[str]:
    if not isinstance(response, dict):
        return ["Return one JSON object."]
    action = response.get("action")
    if action not in {"stop", "revise"}:
        return ['action must be "stop" or "revise".']
    if action == "stop":
        return ["A stop response must not contain model or patch."] if "model" in response or "patch" in response else []
    if mode == "rewrite":
        if "patch" in response or not isinstance(response.get("model"), dict):
            return ["Rewrite mode requires a complete model object and no patch field."]
        return []
    if mode != "local":
        raise ValueError("editing mode must be local or rewrite")
    if "model" in response:
        return ["Local mode requires patch.operations, not a complete model. Return explicit edits to current_model."]
    patch = response.get("patch")
    if not isinstance(patch, dict) or not isinstance(patch.get("operations"), list):
        return ["Missing patch.operations: return an object containing a list of edit operations."]
    if not patch["operations"]:
        return ['revise requires at least one operation; use action="stop" when no change is needed.']
    errors = []
    fields = {"add_relation": "relation", "remove_relation": "relation", "set_marking": "marking",
              "add_event": "event", "remove_event": "id", "update_event": "changes"}
    for index, op in enumerate(patch["operations"]):
        if not isinstance(op, dict) or op.get("op") not in fields:
            errors.append(f"operations[{index}] has an unknown or missing op.")
            continue
        name = op["op"]
        field = fields[name]
        if not isinstance(op.get("evidence"), str) or not op["evidence"].strip():
            errors.append(f"operations[{index}] requires a nonempty evidence string.")
        if field == "id":
            if not isinstance(op.get("id"), str) or not op["id"]:
                errors.append(f"operations[{index}] requires an event id string.")
        elif not isinstance(op.get(field), dict):
            errors.append(f"operations[{index}] requires a {field} object.")
        if name == "update_event" and (not isinstance(op.get("id"), str) or not op["id"]):
            errors.append(f"operations[{index}] update_event requires an event id string.")
        if field == "relation" and isinstance(op.get(field), dict):
            if any(not isinstance(op[field].get(k), str) or not op[field][k] for k in ("type", "sourceId", "targetId")):
                errors.append(f"operations[{index}].relation requires type, sourceId, targetId strings.")
    return errors


def request_edit(call, request: dict, retries: int = 0) -> tuple[dict | None, list[dict]]:
    """Retries consume calls but neither change the graph nor expose evaluation data."""
    if retries not in (0, 1):
        raise ValueError("format retries must be 0 or 1")
    attempts = []
    current = dict(request, format_attempt=0)
    for number in range(retries + 1):
        response = call(current)
        errors = response_errors(response, request["mode"])
        attempts.append({"attempt": number, "errors": errors})
        if not errors:
            return response, attempts
        current = dict(request, format_attempt=number + 1,
                       format_feedback={"errors": errors, "previous_response": response,
                                        "instruction": "Correct the output contract using the same requirements and unchanged current_model. Do not add new business requirements."})
    return None, attempts
