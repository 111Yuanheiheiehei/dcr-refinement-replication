"""Reference models enter here, never in inference requests."""

import unicodedata

from .engine import Engine
from .model import Model, behavior_blockers, structural_issues


def normalized_label(label: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split())


def align_events(predicted: Model, reference: Model, explicit: dict | None = None) -> dict:
    pred = {e.id: e for e in predicted.events}
    gold = {e.id: e for e in reference.events}
    mapping = dict(explicit or {})
    if set(mapping) - pred.keys() or set(mapping.values()) - gold.keys():
        raise ValueError("alignment contains unknown event IDs")
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("alignment must be one-to-one")
    used = set(mapping.values())
    for ident in sorted(pred):
        if ident not in mapping and ident in gold and ident not in used:
            mapping[ident] = ident
            used.add(ident)
    labels = {normalized_label(e.label) for e in predicted.events}
    for label in sorted(labels):
        ps = [e.id for e in predicted.events if e.id not in mapping and normalized_label(e.label) == label]
        gs = [e.id for e in reference.events if e.id not in used and normalized_label(e.label) == label]
        if len(ps) == len(gs) == 1:
            mapping[ps[0]] = gs[0]
            used.add(gs[0])
    return mapping


def score(tp: int, predicted: int, reference: int) -> dict:
    precision = tp / predicted if predicted else (1.0 if not reference else 0.0)
    recall = tp / reference if reference else 1.0
    return {"tp": tp, "predicted": predicted, "reference": reference,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def structural_scores(predicted: Model, reference: Model, explicit: dict | None = None) -> dict:
    for name, model in (("predicted", predicted), ("reference", reference)):
        errors = structural_issues(model)
        if errors:
            raise ValueError(f"invalid {name}: {errors}")
    mapping = align_events(predicted, reference, explicit)
    gold = {(r.type, r.source, r.target) for r in reference.relations}
    raw = {(r.type, r.source, r.target) for r in predicted.relations}
    hits = sum((kind, mapping.get(src), mapping.get(dst)) in gold for kind, src, dst in raw)
    return {"events": score(len(mapping), len(predicted.events), len(reference.events)),
            "relations": score(hits, len(raw), len(gold)), "alignment": mapping,
            "unmatched_predicted": sorted({e.id for e in predicted.events} - mapping.keys()),
            "unmatched_reference": sorted({e.id for e in reference.events} - set(mapping.values())),
            "scope": "event correspondence and unique relation triples only; not guards, values, roles or equivalence"}


def scenario_scores(model: Model, scenarios: list[dict], mapping: dict) -> dict:
    blockers = behavior_blockers(model)
    if blockers:
        return {"status": "unsupported", "reasons": blockers, "tests": [], "pass_rate": None}
    engine = Engine(model)
    reverse = {target: source for source, target in mapping.items()}
    tests = []
    for case in scenarios:
        if not isinstance(case.get("trace"), list) or not isinstance(case.get("executable"), bool):
            raise ValueError("scenario requires trace and boolean executable")
        if case["executable"] and not isinstance(case.get("accepting"), bool):
            raise ValueError("executable scenario requires boolean accepting")
        unknown = [e for e in case["trace"] if e not in reverse]
        if unknown:
            tests.append({"id": case["id"], "pass": False, "reason": "unmatched events", "events": unknown})
            continue
        actual = engine.replay([reverse[e] for e in case["trace"]])
        passed = actual["executable"] == case["executable"]
        if case["executable"]:
            passed = passed and actual["accepting"] == case["accepting"]
        tests.append({"id": case["id"], "pass": passed, "actual": actual})
    return {"status": "ok", "tests": tests,
            "pass_rate": sum(t["pass"] for t in tests) / len(tests) if tests else None}


def evaluate(predicted: Model, reference: Model, scenarios: list[dict], explicit: dict | None = None) -> dict:
    result = structural_scores(predicted, reference, explicit)
    if not scenarios:
        result["behavior"] = {"status": "no_scenarios", "tests": [], "pass_rate": None}
        return result
    gold_mapping = {e.id: e.id for e in reference.events}
    gold_tests = scenario_scores(reference, scenarios, gold_mapping)
    if gold_tests["status"] != "ok" or any(not t["pass"] for t in gold_tests["tests"]):
        result["behavior"] = {"status": "invalid_or_unsupported_reference_scenarios",
                              "reference_checks": gold_tests, "pass_rate": None, "tests": []}
    else:
        result["behavior"] = scenario_scores(predicted, scenarios, result["alignment"])
    return result
