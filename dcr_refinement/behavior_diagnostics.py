"""Bounded paired-trace witnesses for obligations introduced by a DCR edit."""

from collections import deque

from .engine import Engine
from .model import Model


def new_obligation_witnesses(before: Model, after: Model,
                             max_pairs: int = 1000, max_witnesses: int = 3) -> dict:
    """Show traces that were complete before but leave new pending work after."""
    old, new = Engine(before), Engine(after)
    initial = (old.initial, new.initial)
    queue = deque([(initial, [])])
    seen = {initial}
    witnesses = []
    truncated = False
    while queue:
        (old_state, new_state), trace = queue.popleft()
        old_pending = old_state.pending & old_state.included
        new_pending = new_state.pending & new_state.included
        introduced = sorted(new_pending - old_pending)
        if old.accepting(old_state) and not new.accepting(new_state) and introduced:
            witnesses.append({"trace": trace, "new_pending": introduced,
                              "before_accepting": True, "after_accepting": False})
            if len(witnesses) >= max_witnesses:
                break
        for event in sorted(old.ids & new.ids):
            if not old.enabled(old_state, event) or not new.enabled(new_state, event):
                continue
            pair = (old.step(old_state, event), new.step(new_state, event))
            if pair not in seen:
                if len(seen) >= max_pairs:
                    truncated = True
                    continue
                seen.add(pair)
                queue.append((pair, trace + [event]))
    return {"witnesses": witnesses, "complete": not truncated and not queue,
            "scope": "paired executable traces only; new obligations need requirement evidence"}


def check_permanent_exclusions(model: Model, rules: list[dict], max_states: int = 1000) -> dict:
    """Check that an event stays disabled after a named event has occurred."""
    if max_states < 1:
        raise ValueError("max_states must be positive")
    engine = Engine(model)
    queue = deque([engine.initial])
    paths = {engine.initial: []}
    truncated = False
    while queue:
        state = queue.popleft()
        for rule in rules:
            if rule["after"] in state.executed and engine.enabled(state, rule["event"]):
                return {"status": "violated", "after": rule["after"],
                        "event": rule["event"], "trace": paths[state] + [rule["event"]],
                        "states": len(paths)}
        for event in sorted(engine.ids):
            if not engine.enabled(state, event):
                continue
            nxt = engine.step(state, event)
            if nxt not in paths:
                if len(paths) >= max_states:
                    truncated = True
                else:
                    paths[nxt] = paths[state] + [event]
                    queue.append(nxt)
    return {"status": "unknown" if truncated else "satisfied", "states": len(paths),
            "scope": "reachable states of the bounded core DCR model"}
