"""Read-only discovery and import of main JSON/XML models."""

import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from .model import Event, Marking, Model, from_dict, normalize_relations


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Case:
    id: str
    directory: Path
    text: Path | None
    json_model: Path | None
    xml_model: Path | None
    issues: list[str]


def discover(root: Path) -> list[Case]:
    if not root.is_dir():
        raise ValueError(f"dataset directory not found: {root}")
    cases = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        jsons = sorted(p for p in folder.glob("*.json")
                       if not re.search(r"part\d+$", p.stem, re.I))
        paired = [p for p in jsons if p.with_suffix(".txt").exists()]
        issues = []
        main = paired[0] if len(paired) == 1 else None
        if main is None:
            issues.append(f"expected one main TXT/JSON pair, found {len(paired)}")
        xml = main.with_suffix(".xml") if main else None
        cases.append(Case(folder.name, folder, main.with_suffix(".txt") if main else None,
                          main, xml if xml and xml.exists() else None, issues))
    return cases


def load_xml(path: Path) -> Model:
    root = ET.parse(path).getroot()
    # Match qualified and unqualified DCR exports consistently.
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    resources = root.find("specification/resources")
    if resources is None:
        raise ValueError("missing specification/resources")
    labels = {n.get("eventId"): n.get("labelId") for n in resources.findall("labelMappings/labelMapping")}
    events = []
    unsupported = []

    def visit(node: ET.Element, parent: str | None = None) -> None:
        for e in node.findall("event"):
            ident = e.attrib["id"]
            dynamic = e.findtext("custom/eventType", "").strip()
            kind = e.get("type", "") or dynamic
            roles = tuple(n.text for n in e.findall("custom/roles/role") if n.text)
            events.append(Event(ident, labels.get(ident, ident), roles, parent, kind))
            if e.get("computation"):
                unsupported.append("computed event values")
            if e.find("custom/eventData/validationRules/rule") is not None:
                unsupported.append("event data validation rules")
            if e.find("custom/eventTypeData/parameter") is not None:
                unsupported.append("effect parameters")
            pre = e.find("precondition")
            if pre is not None and (e.findtext("precondition", "").strip() or
                                    any(v for k, v in pre.attrib.items() if k != "message")):
                unsupported.append("event expression preconditions")
            visit(e, ident)

    container = resources.find("events")
    if container is None:
        raise ValueError("missing resources/events")
    visit(container)
    raw = []
    constraints = root.find("specification/constraints")
    if constraints is not None:
        for group in constraints:
            for r in group:
                if "sourceId" not in r.attrib or "targetId" not in r.attrib:
                    unsupported.append(f"unparsed constraint: {r.tag}")
                    continue
                item = dict(r.attrib, type=r.tag)
                if any(k in r.attrib for k in ("delay", "deadline")):
                    unsupported.append("timed constraint attributes")
                if len(r):
                    unsupported.append("nested constraint configuration")
                raw.append(item)
    marker = root.find("runtime/marking")
    marking = None
    if marker is not None:
        required = ("executed", "included", "pendingResponses")
        if all(marker.find(k) is not None for k in required):
            marking = Marking(*(frozenset(n.attrib["id"] for n in marker.findall(f"{k}/event"))
                                for k in required))
            if any(len(n.attrib) > 1 for k in required for n in marker.findall(f"{k}/event")):
                unsupported.append("extended initial marking attributes")
        if marker.find("globalStore") is not None and len(marker.find("globalStore")):
            unsupported.append("runtime data store")
    for section in ("subProcesses", "variables"):
        n = resources.find(section)
        if n is not None and len(n):
            unsupported.append(section)
    expressions = [dict(e.attrib) for e in resources.findall("expressions/expression")]
    return Model(events, normalize_relations(raw), marking, root.get("title", ""),
                 sorted(set(unsupported)), expressions)


def load_model(path: Path) -> Model:
    return load_xml(path) if path.suffix.lower() == ".xml" else from_dict(read_json(path))


def reference_path(case: Case) -> Path:
    path = case.xml_model or case.json_model
    if path is None:
        raise ValueError(f"no unambiguous reference model: {case.id}")
    return path
