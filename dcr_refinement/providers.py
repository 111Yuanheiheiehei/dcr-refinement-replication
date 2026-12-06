"""Inference adapters. No adapter accepts reference paths or scores."""

import json
import subprocess
from typing import Protocol


class Provider(Protocol):
    def call(self, request: dict) -> dict: ...


class RecordedProvider:
    """Explicit offline fixtures, never presented as live model experiments."""

    def __init__(self, records: list[dict]):
        self.records = list(records)
        self.index = 0

    def call(self, request: dict) -> dict:
        if self.index >= len(self.records):
            raise ValueError("recorded provider exhausted")
        record = self.records[self.index]
        self.index += 1
        if record.get("stage") != request["stage"]:
            raise ValueError("recorded stage does not match request")
        return record["response"]


class CommandProvider:
    """External adapter: JSON stdin -> JSON stdout, shell disabled."""

    def __init__(self, argv: list[str], timeout: float = 120):
        if not argv or any(not isinstance(s, str) for s in argv) or timeout <= 0:
            raise ValueError("command requires argv strings and a positive timeout")
        self.argv = argv
        self.timeout = timeout

    def call(self, request: dict) -> dict:
        completed = subprocess.run(self.argv, input=json.dumps(request, ensure_ascii=False),
                                   text=True, encoding="utf-8", capture_output=True,
                                   timeout=self.timeout, shell=False, check=False)
        if completed.returncode:
            # Provider stderr can contain credentials; do not put it in experiment logs.
            raise RuntimeError(f"provider exited with code {completed.returncode}")
        response = json.loads(completed.stdout)
        if not isinstance(response, dict):
            raise ValueError("provider output must be a JSON object")
        return response
