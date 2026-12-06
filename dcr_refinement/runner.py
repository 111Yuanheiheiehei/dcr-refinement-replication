"""Bounded experiment orchestration, storage and provenance."""

import csv
import hashlib
import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .dataset import discover, load_model, read_json, reference_path, sha256
from .deepseek import DeepSeekProvider
from .evaluation import evaluate
from .model import from_dict, normalize_relations, structural_issues
from .providers import CommandProvider, RecordedProvider
from .protocol import request_edit
from .refinement import apply_patch, check_confirmed_scenarios, review


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def new_run(root: Path, prefix: str) -> Path:
    directory = root / (prefix + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def source_hashes() -> dict:
    root = Path(__file__).parent
    return {str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))}


def run_experiment(config_path: Path) -> Path:
    config_path = config_path.resolve()
    config = read_json(config_path)
    base = config_path.parent
    resolve = lambda p: (base / p).resolve()
    dataset = resolve(config["dataset"])
    output = resolve(config["output"])
    if output == dataset or dataset in output.parents:
        raise ValueError("experiment output must not be inside the source dataset")
    mode = config.get("mode", "single")
    if mode not in {"single", "local", "rewrite"}:
        raise ValueError("mode must be single, local or rewrite")
    rounds = config.get("max_rounds", 2)
    if not isinstance(rounds, int) or not 0 <= rounds <= 20:
        raise ValueError("max_rounds must be an integer in [0,20]")
    state_limit = config.get("max_states", 1000)
    if not isinstance(state_limit, int) or state_limit < 1:
        raise ValueError("max_states must be positive")
    format_retries = config.get("format_retries", 0)
    if type(format_retries) is not int or format_retries not in (0, 1):
        raise ValueError("format_retries must be 0 or 1")
    ids = config["cases"]
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError("cases must be a nonempty list without duplicates")
    cases = {c.id: c for c in discover(dataset)}
    if set(ids) - cases.keys():
        raise ValueError("unknown case IDs")
    if any(cases[i].issues for i in ids):
        raise ValueError("selected cases have ambiguous or missing main files; run audit")
    provider_config = config["provider"]
    kind = provider_config["kind"]
    if kind not in {"recorded", "command", "deepseek"}:
        raise ValueError("provider.kind must be recorded, command or deepseek")
    if any(key in provider_config for key in ("api_key", "key", "authorization")):
        raise ValueError("credentials must be stored in the environment or .env, not experiment config")
    provider_name = {"recorded": "OFFLINE_FIXTURE_NOT_LLM_EXPERIMENT", "command": "EXTERNAL_COMMAND",
                     "deepseek": "DEEPSEEK_API"}[kind]
    directory = new_run(output, "run")
    write_json(directory / "config.json", config)
    manifest = {"version": __version__, "python": platform.python_version(),
                "created_utc": datetime.now(timezone.utc).isoformat(), "provider": provider_name,
                "mode": mode, "source_hashes": source_hashes(), "config_sha256": sha256(config_path),
                "inputs": {}, "status": "running",
                "limitations": ["deterministic coordinator/tool reviewer, not a reproduction of MAO",
                                "no automatic semantic evidence verification", "no active-question policy yet"]}
    write_json(directory / "manifest.json", manifest)
    rows = []
    instructions = (Path(__file__).parent / "prompts" / "modeling.txt").read_text(encoding="utf-8")
    manifest["prompt_sha256"] = hashlib.sha256(instructions.encode("utf-8")).hexdigest()
    prompt_root = Path(__file__).parent / "prompts"
    edit_file = "local_edit.txt" if mode == "local" else "rewrite.txt"
    edit_instructions = (prompt_root / "semantics.txt").read_text(encoding="utf-8") + "\n" + (prompt_root / edit_file).read_text(encoding="utf-8")
    manifest["edit_prompt_sha256"] = hashlib.sha256(edit_instructions.encode("utf-8")).hexdigest()
    manifest["protocol_version"] = "mode-specific-v2"
    write_json(directory / "prompts.json", {"generate": instructions, "refine": edit_instructions})
    for ident in ids:
        case = cases[ident]
        case_dir = directory / "case_results" / ident
        case_dir.mkdir(parents=True)
        logs = []
        start = time.perf_counter()
        current = None
        row = {"case_id": ident, "status": "failed", "event_f1": None, "relation_f1": None,
               "scenario_pass_rate": None, "calls": 0, "accepted_changes": 0,
               "rejected_changes": 0, "input_tokens": None, "output_tokens": None,
               "format_retries": 0, "seconds": 0, "provider": provider_name}
        try:
            annotation_path = config.get("annotations", {}).get(ident)
            annotation = read_json(resolve(annotation_path)) if annotation_path else {}
            public = annotation.get("public", {})
            evaluation = annotation.get("evaluation", {})
            # Whitelisted public fields only; gold scenarios/mappings never reach the provider.
            requirements = case.text.read_text(encoding="utf-8-sig")
            initial_context = {"requirements": requirements, "instructions": instructions,
                               "initial_facts": public.get("initial_facts", [])}
            manifest["inputs"][ident] = {"text": sha256(case.text), "reference": sha256(reference_path(case)),
                                         "annotation": sha256(resolve(annotation_path)) if annotation_path else None}
            if kind == "recorded":
                record_path = resolve(provider_config["records"][ident])
                provider = RecordedProvider(read_json(record_path))
                manifest["inputs"][ident]["records"] = sha256(record_path)
            elif kind == "deepseek":
                provider = DeepSeekProvider(provider_config, resolve(provider_config["env_file"]) if provider_config.get("env_file") else None)
            else:
                provider = CommandProvider(provider_config["argv"], provider_config.get("timeout", 120))

            def call(request: dict) -> dict:
                tick = time.perf_counter()
                entry = {"request": request}
                logs.append(entry)
                row["calls"] += 1
                try:
                    response = provider.call(request)
                    entry["response"] = response
                    if not isinstance(response, dict):
                        raise ValueError("response must be an object")
                    return response
                except Exception as exc:
                    entry["error_type"] = type(exc).__name__
                    raise
                finally:
                    entry["seconds"] = time.perf_counter() - tick
                    write_json(case_dir / "calls.json", logs)

            saved_initial = config.get("initial_models", {}).get(ident)
            if saved_initial:
                initial_path = resolve(saved_initial)
                current = from_dict(read_json(initial_path))
                manifest["inputs"][ident]["initial_model_sha256"] = sha256(initial_path)
                manifest["inputs"][ident]["initial_model_path"] = str(initial_path)
            else:
                response = call({"stage": "generate", **initial_context})
                current = from_dict(response["model"])
            errors = structural_issues(current)
            if errors:
                raise ValueError(f"invalid generated model: {errors}")
            write_json(case_dir / "initial_model.json", current.to_dict())
            write_json(case_dir / "initial_review.json", review(current, state_limit))
            initial = from_dict(current.to_dict())
            protected = list(public.get("protected_relations", []))
            if not set(normalize_relations(protected)).issubset(current.relations):
                raise ValueError("initial model is missing a declared protected relation")
            corrections = public.get("corrections", [])
            confirmed_scenarios = public.get("confirmed_scenarios", [])
            history = []
            last_rejection = None
            for turn in range(0 if mode == "single" else rounds):
                if turn < len(corrections):
                    history.append(corrections[turn])
                feedback = review(current, state_limit)
                request = {"stage": "refine", **initial_context, "mode": mode,
                           "instructions": edit_instructions,
                           "round": turn + 1, "current_model": current.to_dict(),
                           "feedback": feedback, "corrections": history,
                           "protected_relations": protected,
                           "confirmed_scenarios": confirmed_scenarios,
                           "last_rejection": last_rejection}
                response, format_attempts = request_edit(call, request, format_retries)
                row["format_retries"] += len(format_attempts) - 1
                write_json(case_dir / f"format_round_{turn + 1}.json", format_attempts)
                if response is None:
                    last_rejection = "; ".join(format_attempts[-1]["errors"])
                    row["rejected_changes"] += 1
                    write_json(case_dir / f"change_{turn + 1}.json", {
                        "round": turn + 1, "accepted": False, "failure_kind": "output_protocol",
                        "rejection": last_rejection, "format_attempts": format_attempts})
                    continue
                if response.get("action") == "stop":
                    if turn + 1 >= len(corrections):
                        break
                    continue
                if response.get("action") != "revise":
                    raise ValueError("refine response.action must be stop or revise")
                record = {"round": turn + 1, "accepted": False}
                try:
                    candidate = apply_patch(current, response["patch"], protected) if mode == "local" else from_dict(response["model"])
                    errors = structural_issues(candidate)
                    if errors:
                        raise ValueError(str(errors))
                    if not set(normalize_relations(protected)).issubset(candidate.relations):
                        raise ValueError("rewrite violates protected relations")
                    candidate_review = review(candidate, state_limit)
                    record["review"] = candidate_review
                    if not feedback["behavior_blockers"] and candidate_review["behavior_blockers"]:
                        raise ValueError("candidate loses supported behavior validation")
                    checks = candidate_review["verification"]
                    if checks and (checks["deadlocks"] or checks["unfinishable_states"]):
                        raise ValueError("candidate contains a proven state with no completion")
                    check_confirmed_scenarios(candidate, confirmed_scenarios)
                    current = candidate
                    last_rejection = None
                    record["accepted"] = True
                    row["accepted_changes"] += 1
                    write_json(case_dir / f"model_round_{turn + 1}.json", current.to_dict())
                except (KeyError, TypeError, ValueError) as exc:
                    record["rejection"] = str(exc)
                    last_rejection = str(exc)
                    row["rejected_changes"] += 1
                write_json(case_dir / f"change_{turn + 1}.json", record)
            # Gold is loaded only after all inference calls have finished.
            reference = load_model(reference_path(case))
            if "reference_marking" in evaluation:
                if reference.marking is not None:
                    raise ValueError("cannot override a reference marking already present")
                from .model import Marking
                reference.marking = Marking.from_dict(evaluation["reference_marking"])
            scenarios = evaluation.get("scenarios", [])
            metrics = evaluate(current, reference, scenarios, evaluation.get("alignment"))
            before = evaluate(initial, reference, scenarios, evaluation.get("alignment"))
            before_tests = {t["id"]: t["pass"] for t in before["behavior"].get("tests", [])}
            after_tests = {t["id"]: t["pass"] for t in metrics["behavior"].get("tests", [])}
            comparable = bool(before_tests) and before_tests.keys() == after_tests.keys()
            metrics["initial"] = before
            metrics["new_scenario_failures"] = sum(before_tests[k] and not after_tests[k] for k in before_tests) if comparable else None
            metrics["fixed_scenarios"] = sum(not before_tests[k] and after_tests[k] for k in before_tests) if comparable else None
            write_json(case_dir / "metrics.json", metrics)
            row.update(status="ok", event_f1=metrics["events"]["f1"], relation_f1=metrics["relations"]["f1"],
                       scenario_pass_rate=metrics["behavior"]["pass_rate"])
        except Exception as exc:
            write_json(case_dir / "error.json", {"type": type(exc).__name__, "message": str(exc)})
        finally:
            if current is not None:
                write_json(case_dir / "final_model.json", current.to_dict())
            row["seconds"] = time.perf_counter() - start
            for name in ("input_tokens", "output_tokens"):
                values = []
                for entry in logs:
                    response = entry.get("response")
                    usage = response.get("usage") if isinstance(response, dict) else None
                    values.append(usage.get(name) if isinstance(usage, dict) else None)
                if values and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in values):
                    row[name] = sum(values)
            rows.append(row)
            write_json(directory / "manifest.json", manifest)
    with (directory / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    successes = sum(r["status"] == "ok" for r in rows)
    manifest["status"] = "complete" if successes == len(rows) else "completed_with_errors"
    write_json(directory / "manifest.json", manifest)
    lines = ["# Experiment Summary", "", f"Provider: {provider_name}", f"Mode: {mode}",
             f"Cases: {len(rows)}; successful: {successes}; failed: {len(rows) - successes}", "",
             "Recorded runs validate software plumbing, not LLM quality or paper contributions.",
             "Behavior metrics may be unavailable. See per-case metrics and review reasons.",
             "All scores cover only declared scopes; no full semantic-equivalence claim."]
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory
