"""Synthetic development fixtures, not samples from the user's corpus.

Private business briefs are accessible to the simulated user only. Gold models
are constructed for post-inference evaluation, never for proposal generation.
"""

from .model import Event, Marking, Model, Relation


def cases():
    specs = [
        ("S01", "Submit metadata", "View document", "View the document after submitting metadata.",
         "Viewing requires prior metadata submission, but viewing is optional.", ["condition"]),
        ("S02", "Receive payment", "Issue receipt", "After payment, issue a receipt.",
         "Every payment creates a receipt obligation. A receipt may also be issued before payment.", ["response"]),
        ("S03", "Approve application", "Release funds", "Release funds after approval.",
         "Approval is required before release, and approval also obliges a later release.", ["condition", "response"]),
        ("S04", "Receive alert", "Perform inspection", "Inspect after an alert.",
         "An alert creates an inspection obligation. Preventive inspections without an alert remain allowed.", ["response"]),
        ("S05", "Complete review", "Publish report", "Publish the report after review.",
         "Publishing needs a prior review. A reviewed report may remain unpublished without an obligation.", ["condition"]),
    ]
    for ident, a, b, requirement, brief, target in specs:
        model = Model([Event("A", a), Event("B", b), Event("C", "Archive record")],
                      [Relation("condition", "B", "C")],
                      Marking(included=frozenset({"A", "B", "C"})))
        yield {"id": ident, "origin": "synthetic_development", "model": model.to_dict(),
               "requirement": requirement, "selected_events": ["A", "B"],
               "protected": [{"type": "condition", "sourceId": "B", "targetId": "C"}],
               "private_business_brief": brief, "private_target_types": target}


def gold(case):
    from .model import from_dict
    model = from_dict(case["model"])
    model.relations.extend(Relation(t, "A", "B") for t in case["private_target_types"])
    return model
