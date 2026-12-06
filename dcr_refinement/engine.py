"""Finite-state semantics for flat, untimed, unguarded five-relation DCR."""

from collections import deque

from .model import Marking, Model, behavior_blockers


class Engine:
    def __init__(self, model: Model):
        blockers = behavior_blockers(model)
        if blockers:
            raise ValueError("unsupported behavior validation: " + "; ".join(blockers))
        self.model = model
        self.initial = model.marking
        self.ids = {e.id for e in model.events}

    def enabled(self, state: Marking, event: str) -> bool:
        if event not in self.ids or event not in state.included:
            return False
        for r in self.model.relations:
            if r.target != event or r.source not in state.included:
                continue
            if r.type == "condition" and r.source not in state.executed:
                return False
            if r.type == "milestone" and r.source in state.pending:
                return False
        return True

    def step(self, state: Marking, event: str) -> Marking:
        if not self.enabled(state, event):
            raise ValueError(f"event not enabled: {event}")
        targets = lambda kind: {r.target for r in self.model.relations
                                if r.source == event and r.type == kind}
        return Marking(state.executed | {event},
                       (state.included - targets("exclude")) | targets("include"),
                       (state.pending - {event}) | targets("response"))

    @staticmethod
    def accepting(state: Marking) -> bool:
        return not (state.pending & state.included)

    def replay(self, trace: list[str]) -> dict:
        state = self.initial
        for i, event in enumerate(trace):
            if not self.enabled(state, event):
                return {"executable": False, "accepting": None, "blocked_index": i,
                        "blocked_event": event, "state": state.to_dict()}
            state = self.step(state, event)
        return {"executable": True, "accepting": self.accepting(state),
                "blocked_index": None, "state": state.to_dict()}

    def explore(self, max_states: int = 10000) -> dict:
        if max_states < 1:
            raise ValueError("max_states must be positive")
        queue = deque([self.initial])
        paths = {self.initial: []}
        reverse = {self.initial: set()}
        accepting = set()
        deadlocks = []
        truncated = False
        while queue:
            state = queue.popleft()
            if self.accepting(state):
                accepting.add(state)
            enabled = sorted(e for e in self.ids if self.enabled(state, e))
            if not enabled and not self.accepting(state):
                deadlocks.append({"trace": paths[state], "state": state.to_dict()})
            for event in enabled:
                nxt = self.step(state, event)
                if nxt not in paths:
                    if len(paths) >= max_states:
                        truncated = True
                        continue
                    paths[nxt] = paths[state] + [event]
                    reverse[nxt] = set()
                    queue.append(nxt)
                reverse[nxt].add(state)
        can_finish = set(accepting)
        todo = list(accepting)
        while todo:
            for prev in reverse[todo.pop()]:
                if prev not in can_finish:
                    can_finish.add(prev)
                    todo.append(prev)
        unfinishable = None if truncated else [
            {"trace": paths[s], "state": s.to_dict()} for s in paths if s not in can_finish]
        return {"states": len(paths), "complete": not truncated, "deadlocks": deadlocks,
                "unfinishable_states": unfinishable,
                "scope": "reachable completion possibility; not universal liveness or business correctness"}
