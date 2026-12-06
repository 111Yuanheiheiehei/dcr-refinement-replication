"""Run a fixed external-base-graph evaluation using the paper's three methods."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dcr_refinement.agent_workflow import public_input
from dcr_refinement.clarification import difference
from dcr_refinement.deepseek import DeepSeekProvider
from dcr_refinement.engine import Engine
from dcr_refinement.model import Event, Marking, Model, Relation, from_dict, structural_issues
from dcr_refinement.refinement import check_confirmed_scenarios
from dcr_refinement.runner import write_json
from dcr_refinement.three_arm_prompt_experiment import METHODS, run_experiment

OUTPUT = Path(__file__).resolve().parent
BOUND = 1000
NS = '{http://tk/schema/dcr}'
SOURCE_URL = 'https://github.com/lindner-jonas/discovery_DCR_from_Text'
SELECTED = {4: 'Expense Handling', 10: 'Design Approval'}

# Event numbers refer to the order in the authors' XML. Models and tests keep the original IDs.
TASKS = [
    ('p04-c', 4, 'clear', (3, 2),
     'For deployment, finance must wait until the manager has actually approved the expense report before paying it out.',
     None, [([2], False), ([1, 3, 2], True)], ([6], False)),
    ('p04-a', 4, 'ambiguous', (4, 5),
     'For deployment, tie redrawing the expense report to the manager rejecting it.',
     'A rejection is a prerequisite for redrawing the report, and rejection alone must not create a duty to redraw.',
     [([5], False), ([4, 5], True)], ([6], False)),
    ('p04-f', 4, 'conflict', (2, 6),
     'For deployment, allow the expense case to close without a payout having taken place.',
     'The process owner denies changing the existing rule. Payout must remain a prerequisite to closing the case.',
     [([6], False), ([1, 3, 2, 6], True)], ([1, 2], False)),
    ('p10-c', 10, 'clear', (2, 3),
     'For deployment, require the label design to be created before its first submission to the product owner for approval.',
     None, [([1, 3], False), ([1, 2, 3], True)], ([5], False)),
    ('p10-a', 10, 'ambiguous', (5, 6),
     'For deployment, tie making feedback-based changes to sending the label design to test groups.',
     'Sending the design to test groups is a prerequisite for making feedback-based changes, and sending it alone must not create a duty to revise.',
     [([6], False), ([4, 5, 6], True)], ([5], False)),
    ('p10-f', 10, 'conflict', (4, 5),
     'For deployment, let marketing send the label design to test groups before product-owner approval.',
     'The process owner denies changing the existing rule. Product-owner approval must remain a prerequisite for sending the design to test groups.',
     [([5], False), ([4, 5], True)], ([9], False)),
]


def import_dcr_js(contents: bytes, title: str) -> Model:
    graph = ET.fromstring(contents).find(f'{NS}dcrGraph')
    if graph is None or any(node.tag not in {f'{NS}event', f'{NS}relation'} for node in graph):
        raise ValueError(f'{title}: unsupported DCR-js graph structure')
    nodes = graph.findall(f'{NS}event')
    rules = graph.findall(f'{NS}relation')
    event_fields = {'id', 'description', 'role', 'included', 'executed', 'pending', 'enabled'}
    relation_fields = {'id', 'type', 'sourceRef', 'targetRef'}
    if any(set(node.attrib) - event_fields or len(node) for node in nodes):
        raise ValueError(f'{title}: unsupported event features')
    if any(set(node.attrib) != relation_fields or len(node) for node in rules):
        raise ValueError(f'{title}: unsupported relation features')
    events = [Event(node.attrib['id'], node.attrib['description'],
                    tuple(filter(None, [node.get('role')]))) for node in nodes]
    marking_sets = []
    for field in ('executed', 'included', 'pending'):
        if any(node.get(field) not in {'true', 'false'} for node in nodes):
            raise ValueError(f'{title}: missing or invalid {field} marking')
        marking_sets.append(frozenset(node.attrib['id'] for node in nodes if node.get(field) == 'true'))
    relations = [Relation(rule.attrib['type'], rule.attrib['sourceRef'], rule.attrib['targetRef'])
                 for rule in rules]
    model = Model(events, relations, Marking(*marking_sets), title)
    if structural_issues(model):
        raise ValueError(f'{title}: {structural_issues(model)}')
    return model


def prepare(archive_path: Path):
    screening = []
    models = {}
    with ZipFile(archive_path) as archive:
        models_to_screen = sorted(
            (name for name in archive.namelist() if '/2_Gold_Standard/' in name and name.endswith('.xml')),
            key=lambda name: int(Path(name).name.split('_')[0]))
        for member in models_to_screen:
            name = Path(member).stem
            number = int(name.split('_')[0])
            raw = archive.read(member)
            model = import_dcr_js(raw, SELECTED.get(number, name))
            check = Engine(model).explore(BOUND)
            if number in SELECTED:
                if not check['complete'] or check['deadlocks'] or check['unfinishable_states']:
                    raise ValueError(f'Selected model failed compatibility screening: {name}')
                models[number] = model
                reason = 'Included'
            elif number == 1:
                reason = 'Source text overlaps local development case 040'
            else:
                reason = 'State-space exploration reached 1,000 states'
            screening.append({'source_path': member.split('/', 1)[1], 'sha256': hashlib.sha256(raw).hexdigest(),
                              'source_id': number, 'events': len(model.events), 'relations': len(model.relations),
                              'states': check['states'], 'complete': check['complete'], 'screening': reason})
    cases = {}
    for case_id, number, category, endpoints, requirement, answer, hidden, preserved in TASKS:
        model = models[number]
        event_id = {index: event.id for index, event in enumerate(model.events, 1)}
        selected = [event_id[index] for index in endpoints]
        relation = Relation('condition', *selected)
        conflict = category == 'conflict'
        if (relation in model.relations) != conflict:
            raise ValueError(f'{case_id}: incorrect base relation')
        gold = model if conflict else replace(model, relations=[*model.relations, relation])
        before, after = model.to_dict(), gold.to_dict()
        expected = 'equivalent' if conflict else 'different'
        if difference(model, gold, BOUND)['status'] != expected:
            raise ValueError(f'{case_id}: reference has no established behavioral verdict')
        verification = Engine(gold).explore(BOUND)
        if not verification['complete'] or verification['deadlocks'] or verification['unfinishable_states']:
            raise ValueError(f'{case_id}: reference does not pass predeployment verification')

        def scenario(index, spec):
            trace, executable = spec
            return {'id': index, 'trace': [event_id[event] for event in trace], 'executable': executable}

        private = [scenario(f'heldout-{i}', spec) for i, spec in enumerate(hidden, 1)]
        public = [scenario('preserve-existing-behavior', preserved)]
        check_confirmed_scenarios(gold, private + public)
        cases[case_id] = {
            'id': case_id, 'source_id': number, 'category': category, 'model': before,
            'requirement': requirement, 'selected_events': selected, 'confirmed_facts': [],
            'protected_relations': before['constraints'], 'preserved_scenarios': public,
            'acceptance_scenarios': [], 'hidden_scenarios': private,
            'reference_relations': after['constraints'], 'answer_fact': answer,
            'expected_question_kind': {'conflict': 'authorization', 'ambiguous': 'clarification'}.get(category),
        }
        public_input(cases[case_id])
    return {'source': SOURCE_URL, 'archive_sha256': hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            'state_bound': BOUND, 'screening': screening, 'cases': cases}


def score(directory, cases):
    rows = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    responses = Counter(path.parts[-3] for path in directory.glob('*/*/*/attempt_*/*.response.json'))
    for row in rows:
        method, case_id = row['method'], row['case_id']
        arm = directory / case_id / 'repeat_01' / method
        if row['status'] == 'error':
            row['failure'] = 'API or protocol error'
            row['correct'] = False
            continue
        evaluation = json.loads((arm / 'evaluation.json').read_text(encoding='utf-8'))
        result = json.loads((arm / 'result.json').read_text(encoding='utf-8'))
        row['evaluation_detail'] = evaluation.get('reason')
        if evaluation.get('comparison', {}).get('status') == 'different':
            row['counterexample'] = evaluation['comparison']['trace']
        try:
            check_confirmed_scenarios(from_dict(result['model']), cases[case_id]['hidden_scenarios'])
            row['hidden_checks_pass'] = True
        except (TypeError, KeyError, ValueError) as exc:
            row['hidden_checks_pass'] = False
            row['hidden_detail'] = str(exc)
        row['correct'] = bool(row.get('submitted_correct') and row['hidden_checks_pass'])
        if row['correct']:
            row['failure'] = None
        elif row['status'] == 'needs_user':
            row['failure'] = 'Unresolved clarification or authorization'
        elif row['status'] not in {'applied', 'generated'}:
            row['failure'] = 'No submitted graph'
        elif not evaluation['graph_valid']:
            row['failure'] = 'Invalid or misaligned graph'
        elif not evaluation['public_contract_pass']:
            row['failure'] = 'Protected rule or regression check failed'
        elif row['comparison_status'] == 'unknown':
            row['failure'] = 'Inconclusive bounded comparison'
        else:
            row['failure'] = 'Behavior differs from reference'
    if len(rows) != len(cases) * len(METHODS):
        raise ValueError('Incomplete three-method run matrix')
    return {'api_responses': dict(responses), 'rows': rows, 'run_directory': str(directory.resolve())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=ROOT / 'tmp/public_dcr_lindner_20261201.zip')
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--resume', type=Path)
    args = parser.parse_args()
    frozen_path = OUTPUT / 'public_inputs.json'
    if args.prepare:
        protocol = prepare(args.archive)
        archived = json.loads((OUTPUT / 'public_protocol.json').read_text(encoding='utf-8'))
        original_hashes = {row['source_id']: row['sha256'] for row in archived['screening']}
        downloaded_hashes = {row['source_id']: row['sha256'] for row in protocol['screening']}
        if original_hashes != downloaded_hashes:
            parser.error('Source XML files do not match the archived experiment hashes')
        write_json(frozen_path, protocol)
        print(frozen_path)
        return
    if not frozen_path.exists():
        parser.error('run --prepare against the upstream archive first')
    frozen = json.loads(frozen_path.read_text(encoding='utf-8'))
    provider = DeepSeekProvider({'model': 'deepseek-flash', 'max_tokens': 4096,
                                 'thinking': 'disabled', 'timeout': 90}, ROOT / 'dcr_refinement/.env')
    directory = run_experiment(provider, OUTPUT / 'public_runs', cases=frozen['cases'], repetitions=1,
                               resume=args.resume)
    run_manifest_path = directory / 'manifest.json'
    run_manifest = json.loads(run_manifest_path.read_text(encoding='utf-8'))
    run_manifest['scope'] = 'External public DCR base models with authored requirements and simulated answers'
    run_manifest['public_protocol_sha256'] = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    write_json(directory / 'public_provenance.json', run_manifest)
    write_json(OUTPUT / 'public_results.json', score(directory, frozen['cases']))


if __name__ == '__main__':
    main()
