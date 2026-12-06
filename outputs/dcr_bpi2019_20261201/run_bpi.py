"""Configure and evaluate category-specific DCR graphs on BPI Challenge 2019."""

import argparse
from collections import Counter
from dataclasses import replace
from datetime import datetime
from hashlib import file_digest, sha256
from itertools import permutations
import json
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from dcr_refinement.agent_workflow import run_case
from dcr_refinement.clarification import difference
from dcr_refinement.deepseek import DeepSeekProvider
from dcr_refinement.engine import Engine
from dcr_refinement.interactive_experiment import RecordingProvider
from dcr_refinement.model import Event, Marking, Model, Relation, from_dict, structural_issues
from dcr_refinement.runner import source_hashes, write_json

SOURCE = 'https://doi.org/10.4121/uuid:d06aff4b-79f0-45e6-8ec8-e19730c248f1'
SOURCE_URL = 'https://data.4tu.nl/file/35ed7122-966a-484e-a0e1-749b64e3366d/864493d1-3a58-47f6-ad6f-27f95f995828'
RULES_URL = 'https://icpmconference.org/2019/icpm-2019/contests-challenges/bpi-challenge-2019/'
BY_GROUP = {'strict': '3-way match, invoice after GR', 'flexible': '3-way match, invoice before GR'}
EVENTS = {'G': 'Record Goods Receipt', 'I': 'Record Invoice Receipt', 'C': 'Clear Invoice'}
REVERSALS = {'Cancel Goods Receipt', 'Cancel Invoice Receipt', 'Cancel Invoice Clearing'}
SIZE = 728558522
MD5 = '4eb909242351193a61e1c15b9c3cc814'
SEED = 'bpi2019-gr-iv-20261201-v1'
SAMPLE_SIZE = 250
BOUND = 1000
MODEL = 'deepseek-flash'
CONDITION = Relation('condition', 'G', 'I')
PROTECTED = [Relation('condition', 'G', 'C'), Relation('condition', 'I', 'C'),
             *(Relation('exclude', event, event) for event in EVENTS)]
STRICT = Model([Event(event, label) for event, label in EVENTS.items()], [*PROTECTED, CONDITION],
               Marking(included=frozenset(EVENTS)), 'Three-way invoice matching')
FLEXIBLE = replace(STRICT, relations=PROTECTED.copy())


def case_config(group):
    model = STRICT.to_dict()
    strict = group == 'strict'
    requirement = (
        'Configure the GR-based three-way verification process so the invoice receipt can only be recorded after goods receipt. '
        'Keep the existing clearing checks and one execution per activity.' if strict else
        'Configure the non-GR-based three-way process. Finance may record an invoice receipt either before or after goods receipt. '
        'Invoice clearing must still wait for both goods receipt and invoice receipt. Keep one execution per activity.')
    preserved = [{'id': 'cannot_clear_without_registered_invoice', 'trace': ['G', 'C'],
                  'executable': False, 'blocked_index': 1}]
    acceptance = [{'id': 'record_before_receipt', 'trace': ['I'], 'executable': not strict}]
    return {'model': model, 'requirement': requirement, 'selected_events': ['G', 'I', 'C'],
            'confirmed_facts': ['The process owner confirms this deployment policy for the selected procurement category.'],
            'protected_relations': model['constraints'] if strict else model['constraints'][:-1],
            'preserved_scenarios': preserved, 'acceptance_scenarios': acceptance}


def oracle(group, sequence):
    """Timestamp order and organizer policy, evaluated without the DCR engine."""
    observed = set()
    for index, event in enumerate(sequence):
        if event == 'I' and group == 'strict' and 'G' not in observed:
            return False, index, 'invoice_before_goods_receipt'
        if event == 'C' and not {'G', 'I'}.issubset(observed):
            return False, index, 'cleared_before_both_receipts'
        observed.add(event)
    return True, None, None


def verify_model(candidate, reference):
    explored = Engine(candidate).explore(BOUND)
    delta = difference(candidate, reference, BOUND)
    observed = set(candidate.relations)
    expected = set(reference.relations)
    return {'structural_issues': structural_issues(candidate), 'states': explored['states'],
            'complete': explored['complete'], 'deadlocks': len(explored['deadlocks']),
            'unfinishable': None if not explored['complete'] else len(explored['unfinishable_states']),
            'protected_retained': len(observed & set(PROTECTED)), 'protected_total': len(PROTECTED),
            'relation_tp': len(expected & observed), 'relation_fp': len(observed - expected),
            'relation_fn': len(expected - observed), 'behavior': delta}


def configure():
    prompts = sorted((ROOT / 'dcr_refinement/prompts').glob('*.txt'))
    protocol = {'source': SOURCE, 'download_url': SOURCE_URL, 'official_rules': RULES_URL,
                'seed': SEED, 'sample_size_per_group': SAMPLE_SIZE, 'state_bound': BOUND,
                'model': MODEL, 'source_hashes': source_hashes(),
                'prompt_hashes': {file.name: sha256(file.read_bytes()).hexdigest() for file in prompts},
                'sample_filter': 'Both category flags agree, exactly one G/I/C, no relevant reversals, distinct UTC timestamps',
                'cases': {group: case_config(group) for group in BY_GROUP},
                'reference_models': {'strict': STRICT.to_dict(), 'flexible': FLEXIBLE.to_dict()}}
    write_json(HERE / 'protocol.json', protocol)
    provider = DeepSeekProvider({'model': MODEL, 'thinking': 'disabled', 'max_tokens': 4096,
                                 'temperature': 0, 'timeout': 90}, ROOT / 'dcr_refinement/.env')
    results = {}
    for group in BY_GROUP:
        record = RecordingProvider(provider, HERE / 'configuration_runs' / group / 'calls')
        result = run_case(record, protocol['cases'][group], max_revisions=1, max_states=BOUND)
        write_json(HERE / 'configuration_runs' / group / 'result.json', result)
        print(group, result['status'], 'responses:', record.calls, flush=True)
        results[group] = result['status']
    return results


def attributes(parent):
    return {child.get('key'): child.get('value') for child in parent if 'key' in child.attrib}


def event_name_time(node):
    name, timestamp = None, None
    for child in node:
        key = child.get('key')
        if key == 'concept:name':
            name = child.get('value')
        elif key == 'time:timestamp':
            timestamp = child.get('value')
        if name is not None and timestamp is not None:
            break
    return name, timestamp


def scan(path):
    if path.stat().st_size != SIZE:
        raise ValueError(f'Expected complete official XES file ({SIZE} bytes)')
    with path.open('rb') as stream:
        checksum = file_digest(stream, 'md5').hexdigest()
    if checksum != MD5:
        raise ValueError('Official XES checksum mismatch')
    reader = ET.iterparse(path, ('start', 'end'))
    _, root = next(reader)
    prefix = root.tag[:-3] if root.tag.endswith('log') else ''
    event_codes = {label: code for code, label in EVENTS.items()}
    categories = {label: group for group, label in BY_GROUP.items()}
    filters = {group: Counter() for group in BY_GROUP}
    cohorts = {group: Counter() for group in BY_GROUP}
    pools = {group: [] for group in BY_GROUP}
    activities = Counter()
    totals = Counter()
    for phase, node in reader:
        if phase != 'end' or node.tag != prefix + 'trace':
            continue
        fields = attributes(node)
        group = categories.get(fields.get('Item Category'))
        totals['cases'] += 1
        if group:
            filters[group]['category_cases'] += 1
        counts = Counter()
        tracked = []
        reversal = False
        for event in node.findall(prefix + 'event'):
            name, timestamp = event_name_time(event)
            activities[name] += 1
            if group and name in event_codes:
                code = event_codes[name]
                counts[code] += 1
                tracked.append((code, timestamp))
            if name in REVERSALS:
                reversal = True
        root.clear()
        if not group:
            continue
        eligibility = filters[group]
        if (fields.get('Goods Receipt') != 'true' or fields.get('GR-Based Inv. Verif.')
                != ('true' if group == 'strict' else 'false')):
            eligibility['flags_disagree'] += 1
        elif any(counts[code] == 0 for code in EVENTS):
            eligibility['missing_target_event'] += 1
        elif any(counts[code] > 1 for code in EVENTS):
            eligibility['repeated_target_event'] += 1
        elif reversal:
            eligibility['reversal'] += 1
        else:
            if any(timestamp is None for _, timestamp in tracked):
                eligibility['missing_timestamp'] += 1
                continue
            dated = sorted((datetime.fromisoformat(ts), code) for code, ts in tracked)
            if any(date.tzinfo is None for date, _ in dated):
                raise ValueError('Expected an offset on all target event timestamps')
            if len({date for date, _ in dated}) != len(EVENTS):
                eligibility['tied_target_timestamps'] += 1
                continue
            order = ''.join(code for _, code in dated)
            key = sha256(f"{SEED}|{fields['concept:name']}".encode()).hexdigest()
            eligibility['eligible'] += 1
            cohorts[group][order] += 1
            pools[group].append((key, order))
    totals['events'] = sum(activities.values())
    if any(len(pool) < SAMPLE_SIZE for pool in pools.values()):
        raise ValueError('Not enough eligible cases for the prespecified sample size')
    report = {'totals': totals, 'screening': filters, 'cohorts': cohorts, 'activities': activities,
              'log_md5': checksum, 'sample': {group: sorted(pool)[:SAMPLE_SIZE] for group, pool in pools.items()}}
    write_json(HERE / 'screened_log.json', report)
    return report


def score(records, strategies):
    summary = {}
    records = list(records)
    for method, graphs in strategies.items():
        summary[method] = {}
        for subgroup in (*BY_GROUP, 'overall'):
            subset = [row for row in records if subgroup == 'overall' or row['group'] == subgroup]
            if graphs is None:
                summary[method][subgroup] = None
                continue
            matrix = Counter()
            first_blocks = Counter()
            first_agreement = 0
            for row in subset:
                expected, index, rule = oracle(row['group'], row['trace'])
                replay = graphs[row['group']].replay(list(row['trace']))
                allowed = replay['executable'] and replay['accepting']
                matrix[f'{int(expected)}{int(allowed)}'] += row['weight']
                if not allowed:
                    first_blocks[replay.get('blocked_event') or 'non_accepting'] += row['weight']
                first_agreement += row['weight'] * (index == replay['blocked_index'] and expected == allowed)
                if row['weight'] == 1:
                    row.setdefault('verdicts', {})[method] = {'accepts': allowed, 'blocked_at': replay.get('blocked_event')}
                    row['expected'] = expected
                    row['official_rule_violation'] = rule
            summary[method][subgroup] = {'tp': matrix['11'], 'tn': matrix['00'], 'fp': matrix['01'], 'fn': matrix['10'],
                                         'first_block_counts': dict(first_blocks), 'first_block_agreement': first_agreement}
    return summary


def load_configured():
    models, diagnostics = {}, {}
    for group, reference in (('strict', STRICT), ('flexible', FLEXIBLE)):
        result_path = HERE / 'configuration_runs' / group / 'result.json'
        if not result_path.is_file():
            diagnostics[group] = {'status': 'not_run'}
            continue
        result = json.loads(result_path.read_text(encoding='utf-8'))
        diagnostics[group] = {'status': result['status'], 'api_responses': result['usage']['calls']}
        if result['status'] == 'applied':
            model = from_dict(result['model'])
            models[group] = Engine(model)
            diagnostics[group].update(verify_model(model, reference))
    return (models if len(models) == len(BY_GROUP) else None), diagnostics


def evaluate(screened):
    configured, diagnostics = load_configured()
    baseline_strict, baseline_flexible = Engine(STRICT), Engine(FLEXIBLE)
    strategies = {'uniform_strict': dict.fromkeys(BY_GROUP, baseline_strict),
                  'uniform_flexible': dict.fromkeys(BY_GROUP, baseline_flexible),
                  'category_configured': configured}
    sample = [{'group': group, 'case_hash': case_hash, 'trace': trace, 'weight': 1}
              for group, selected in screened['sample'].items() for case_hash, trace in selected]
    population = [{'group': group, 'trace': trace, 'weight': weight}
                  for group, cohort in screened['cohorts'].items() for trace, weight in cohort.items()]
    adversarial = [{'group': group, 'trace': ''.join(seq), 'weight': 1}
                   for group in BY_GROUP for seq in permutations(EVENTS)]
    output = {'sample_summary': score(sample, strategies), 'eligible_population_summary': score(population, strategies),
              'all_permutations_summary': score(adversarial, strategies), 'model_checks': diagnostics,
              'sample_rows': sample, 'permutation_rows': adversarial}
    write_json(HERE / 'bpi_results.json', output)
    print(json.dumps(output['sample_summary'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('configure', 'screen', 'evaluate'))
    parser.add_argument('--log', type=Path, default=ROOT / 'tmp/BPI_Challenge_2019.xes')
    args = parser.parse_args()
    if args.mode == 'configure':
        configure()
    elif args.mode == 'screen':
        screened = scan(args.log)
        print(json.dumps({key: screened[key] for key in ('totals', 'screening', 'cohorts')}, indent=2))
    else:
        evaluate(json.loads((HERE / 'screened_log.json').read_text(encoding='utf-8')))
