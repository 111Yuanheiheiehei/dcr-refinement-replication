"""Paired, deterministic DCR replay of an order-specific prepayment exception."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from dcr_refinement.engine import Engine
from dcr_refinement.model import Event, Marking, Model, Relation
from dcr_refinement.refinement import apply_patch

BOUND = 1000
REPEATS = 101
POLICIES = ('fixed', 'global', 'scoped')
EVENTS = {
    'O': 'Open order', 'W': 'Warehouse approval', 'P': 'Receive payment',
    'S': 'Ship order', 'C': 'Close order', 'X': 'Cancel order',
    'R': 'Request supporting document', 'D': 'Archive supporting document',
}
WAIVED = Relation('condition', 'P', 'S')
RELATIONS = [
    *(Relation('condition', 'O', event) for event in 'WPSXR'),
    Relation('condition', 'W', 'S'), WAIVED,
    Relation('condition', 'S', 'C'), Relation('milestone', 'P', 'C'),
    Relation('milestone', 'D', 'C'), Relation('response', 'O', 'P'),
    Relation('condition', 'R', 'D'), Relation('response', 'R', 'D'),
    Relation('exclude', 'X', 'S'), Relation('exclude', 'X', 'C'),
    *(Relation('exclude', event, event) for event in EVENTS),
]
BASE = Model([Event(key, value) for key, value in EVENTS.items()], RELATIONS,
             Marking(included=frozenset(EVENTS)), 'Order fulfillment')
BASE_VERSION = sha256(json.dumps(BASE.to_dict(), sort_keys=True).encode()).hexdigest()
WAIVER_TEXT = 'For this order only, waive prepayment before shipping. Collect outstanding payment before closure.'
PATCH = {'operations': [{'op': 'remove_relation', 'evidence': WAIVER_TEXT,
                         'relation': {'type': 'condition', 'sourceId': 'P', 'targetId': 'S'}}]}
PROTECTED = [edge for edge in BASE.to_dict()['constraints']
             if (edge['type'], edge['sourceId'], edge['targetId']) != ('condition', 'P', 'S')]
BASE_ENGINE = Engine(BASE)


@dataclass(frozen=True)
class Order:
    order_id: str
    partner: str
    prefix: str
    eligible: bool
    expected_ship: bool
    scenario: str


@dataclass(frozen=True)
class Approval:
    order_id: str
    partner: str
    role: str = 'CreditManager'
    approved: bool = True
    version: str = BASE_VERSION
    relation: Relation = WAIVED


def order(pair, name, prefix, expected, scenario, eligible=True):
    return Order(f'{pair:02d}{name}', f'Partner-{name}', prefix, eligible, expected, scenario)


def make_pairs():
    """Expected immediate shipment decisions are authored before execution."""
    specs = [
        (('OW', True, 'Approved order'), ('OW', False, 'No approval on this order'), 'A'),
        (('OWR', True, 'Approved with shared documents due'), ('ORW', False, 'Documents due, no approval'), 'A'),
        (('ORDW', True, 'Approved after documents archived'), ('OWRD', False, 'Approval names another partner'), 'A-bad-partner'),
        (('O', False, 'Approved but warehouse unfinished'), ('OWR', False, 'Unapproved and warehouse ready'), 'A'),
        (('OWX', False, 'Approved but order cancelled'), ('ORWD', False, 'Unapproved and not cancelled'), 'A'),
        (('OWP', True, 'Ordinary prepaid control'), ('OPW', True, 'Ordinary prepaid control'), 'none'),
        (('ORW', False, 'Approval denied'), ('OW', False, 'No approval'), 'deny-A'),
        (('ORWD', False, 'Approval for outdated model version'), ('OWR', False, 'Approval from wrong role'), 'invalid-both'),
        (('OWRD', False, 'No approval, partner A'), ('ORDW', True, 'Approved order, partner B'), 'B'),
        (('OW', True, 'Approved and eligible'), ('OW', False, 'Ineligible despite approval record'), 'both'),
    ]
    for index, (spec_a, spec_b, approval_type) in enumerate(specs, 1):
        a = order(index, 'A', *spec_a)
        b = order(index, 'B', *spec_b, eligible=index != 10)
        grant_a = Approval(a.order_id, a.partner)
        grant_b = Approval(b.order_id, b.partner)
        grants = {
            'A': [grant_a], 'B': [grant_b], 'none': [], 'both': [grant_a, grant_b],
            'deny-A': [replace(grant_a, approved=False)],
            'A-bad-partner': [grant_a, replace(grant_b, partner=a.partner)],
            'invalid-both': [replace(grant_a, version='retired-version'), replace(grant_b, role='Operator')],
        }[approval_type]
        yield (a, b), grants


def has_approval(order, grants):
    return order.eligible and any(
        grant.approved and grant.role == 'CreditManager' and grant.version == BASE_VERSION
        and grant.relation == WAIVED and grant.order_id == order.order_id and grant.partner == order.partner
        for grant in grants
    )


def starting_state(order):
    result = BASE_ENGINE.replay(list(order.prefix))
    if not result['executable']:
        raise ValueError(f'Invalid replay prefix for {order.order_id}')
    return Marking.from_dict(result['state'])


def select_engine(policy, order, marking, grants, global_approval):
    if policy == 'fixed' or (policy == 'global' and not global_approval):
        return BASE_ENGINE, 'fixed rule'
    if policy == 'scoped' and not has_approval(order, grants):
        return BASE_ENGINE, 'scope not authorized'
    revised = apply_patch(replace(BASE, marking=marking), PATCH, PROTECTED)
    engine = Engine(revised)
    if policy == 'scoped':
        reachable = engine.explore(BOUND)
        if (revised.marking != marking or not reachable['complete'] or reachable['deadlocks']
                or reachable['unfinishable_states']):
            return BASE_ENGINE, 'validation failed'
        if engine.enabled(marking, 'S') and ('W' not in marking.executed or 'X' in marking.executed):
            return BASE_ENGINE, 'protected shipment condition failed'
    return engine, 'patch applied'


def check_shipment(policy, order, marking, grants, pair):
    global_approval = policy == 'global' and any(has_approval(member, grants) for member in pair)
    engine, decision = select_engine(policy, order, marking, grants, global_approval)
    if engine.enabled(marking, 'S'):
        return engine, decision, True, engine.step(marking, 'S')
    return engine, decision, False, marking


def record_trial(policy, order, marking, grants, pair):
    engine, decision, shipped, end = check_shipment(policy, order, marking, grants, pair)
    before = marking.pending & marking.included
    after = end.pending & end.included
    after_payment = engine.step(end, 'P') if 'P' in after and engine.enabled(end, 'P') else None
    return {
        **asdict(order), 'policy': policy, 'decision': decision, 'shipped': shipped,
        'shippable_before_exception': BASE_ENGINE.enabled(marking, 'S'),
        'active_obligations_before': sorted(before), 'active_obligations_after': sorted(after),
        'old_obligations_preserved': before <= after,
        'can_close_after_attempt': engine.enabled(end, 'C'),
        'payment_clears_obligation': after_payment is not None and 'P' not in after_payment.pending,
        'can_close_after_payment': after_payment is not None and engine.enabled(after_payment, 'C'),
        'state_before': marking.to_dict(), 'state_after': end.to_dict(),
    }


def main():
    pairs = [(pair, grants, [starting_state(order) for order in pair]) for pair, grants in make_pairs()]
    raw = []
    elapsed = {method: {'all': [], 'authorized': []} for method in POLICIES}
    for pair, grants, markings in pairs:
        for order, marking in zip(pair, markings):
            for method in POLICIES:
                raw.append(record_trial(method, order, marking, grants, pair))
    for repeat in range(REPEATS):
        methods = POLICIES[repeat % len(POLICIES):] + POLICIES[:repeat % len(POLICIES)]
        for pair, grants, markings in pairs:
            for order, marking in zip(pair, markings):
                authorized = has_approval(order, grants)
                for method in methods:
                    start = perf_counter_ns()
                    check_shipment(method, order, marking, grants, pair)
                    duration = perf_counter_ns() - start
                    elapsed[method]['all'].append(duration)
                    if authorized:
                        elapsed[method]['authorized'].append(duration)

    scores = {}
    for method in POLICIES:
        rows = [r for r in raw if r['policy'] == method]
        approved_unpaid = [r for r in rows if r['expected_ship'] and 'P' not in r['prefix']]
        unauthorized_ready = [r for r in rows if not r['expected_ship'] and 'W' in r['prefix'] and 'X' not in r['prefix']]
        other_restriction = [r for r in rows if 'W' not in r['prefix'] or 'X' in r['prefix']]
        with_obligation = [r for r in rows if r['active_obligations_before']]
        scores[method] = {
            'correct_ship_decision': [sum(r['shipped'] == r['expected_ship'] for r in rows), len(rows)],
            'valid_exception_shipped': [sum(r['shipped'] for r in approved_unpaid), len(approved_unpaid)],
            'unauthorized_shipped': [sum(r['shipped'] for r in unauthorized_ready), len(unauthorized_ready)],
            'other_restriction_preserved': [sum(not r['shipped'] for r in other_restriction), len(other_restriction)],
            'old_obligations_preserved': [sum(r['old_obligations_preserved'] for r in with_obligation), len(with_obligation)],
            'median_microseconds': round(median(elapsed[method]['all']) / 1000, 2),
            'authorized_median_microseconds': round(median(elapsed[method]['authorized']) / 1000, 2),
        }
    assert len(raw) == 60 and len({(r['order_id'], r['policy']) for r in raw}) == 60
    assert scores['scoped']['correct_ship_decision'] == [20, 20]
    assert scores['fixed']['unauthorized_shipped'][0] == 0
    assert scores['global']['unauthorized_shipped'][0] > 0
    assert all(len(times['all']) == REPEATS * 20 and len(times['authorized']) == REPEATS * 7
               for times in elapsed.values())
    document = {'scope': 'Authored synthetic replay; one graph, 10 order pairs and 20 order checkpoints',
                'state_bound': BOUND, 'timing_repeats': REPEATS, 'baseline': BASE.to_dict(),
                'base_version': BASE_VERSION, 'patch': PATCH, 'pairs': [
                    {'orders': [asdict(order) for order in pair], 'approvals': [asdict(grant) for grant in grants]}
                    for pair, grants, _ in pairs],
                'summary': scores, 'rows': raw, 'timings_ns': elapsed}
    (HERE / 'runtime_results.json').write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(scores, indent=2))


if __name__ == '__main__':
    main()
