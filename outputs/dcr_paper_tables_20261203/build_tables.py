"""Build publication tables from the original DCR experiment records."""

from collections import Counter
from html import escape
import json
from math import ceil
import os
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MAIN = ROOT / 'dcr_refinement/results/three_arm_prompt_20261110T151646Z_d129e49b'
FEEDBACK = ROOT / 'dcr_refinement/results/verification_feedback_20261110T160752Z_107cc44b/summary.json'
BPI = HERE.parent / 'dcr_bpi2019_20261201/bpi_results.json'
EXTERNAL = HERE.parent / 'dcr_experiments_20261201/public_results.json'
METHODS = {'direct_prompt': 'Direct', 'single': 'Single-agent', 'three_role': 'Three-role'}
STRATEGIES = {'uniform_strict': 'Uniform strict', 'uniform_flexible': 'Uniform flexible',
              'category_configured': 'Category-specific'}
STRATA = ('clear', 'ambiguous', 'conflict', 'overall')
DASH = '—'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def unavailable(row):
    return row['status'] == 'error' or row.get('comparison_status') == 'unknown'


def ratio(n, d):
    return f'{n:,}/{d:,}'


def main_tables():
    rows = read(MAIN / 'summary.json')
    keyed = {(row['case_id'], row['repeat'], row['method']): row for row in rows}
    assert len(rows) == len(keyed) == 180
    outcome, costs = [], []
    for category in STRATA:
        for method, label in METHODS.items():
            batch = [r for r in rows if r['method'] == method and
                     (category == 'overall' or r['category'] == category)]
            assert len(batch) == (60 if category == 'overall' else 20)
            correct = sum(r.get('submitted_correct', False) for r in batch)
            wrong = sum(r['status'] in {'applied', 'generated'} and not unavailable(r)
                        and not r.get('submitted_correct', False) for r in batch)
            waits, rejects, unknown = (sum(r['status'] == 'needs_user' for r in batch),
                                       sum(r['status'] == 'rejected' and not unavailable(r) for r in batch),
                                       sum(unavailable(r) for r in batch))
            assert correct + wrong + waits + rejects + unknown == len(batch)
            pairs = [(keyed[r['case_id'], r['repeat'], 'direct_prompt'], r) for r in batch]
            scored = [(a, b) for a, b in pairs if not unavailable(a) and not unavailable(b)]
            fixes = sum(not a['submitted_correct'] and b['submitted_correct'] for a, b in scored)
            harms = sum(a['submitted_correct'] and not b['submitted_correct'] for a, b in scored)
            calls = sum(r['recorded_api_responses'] for r in batch)
            outcome.append((category.title(), label, ratio(correct, len(batch)), wrong, waits, rejects, unknown,
                            DASH if method == 'direct_prompt' else f'{fixes}/{harms}',
                            DASH if method == 'direct_prompt' else len(pairs) - len(scored), calls))
            if category == 'overall':
                elapsed = sorted(r['seconds'] for r in batch)
                costs.append((label, ratio(correct, len(batch)), calls, f'{calls / len(batch):.2f}',
                              f'{median(elapsed):.2f}', f'{elapsed[ceil(.95 * len(batch)) - 1]:.2f}'))
    assert [row[2] for row in costs] == [60, 78, 237]
    return outcome, costs


def bpi_tables():
    results = read(BPI)
    population = []
    groups = {'strict': 'GR-based', 'flexible': 'Non-GR-based', 'overall': 'Overall'}
    for group, title in groups.items():
        for method, description in STRATEGIES.items():
            score = results['eligible_population_summary'][method][group]
            tp, tn, fp, fn = (score[key] for key in ('tp', 'tn', 'fp', 'fn'))
            population.append((title, description, ratio(tp + tn, tp + tn + fp + fn),
                               f'{tp:,}', f'{tn:,}', f'{fn:,}', f'{fp:,}'))
    controls = []
    for method, description in STRATEGIES.items():
        p = results['all_permutations_summary'][method]['overall']
        s = results['sample_summary'][method]['overall']
        assert sum(s[key] for key in ('tp', 'tn', 'fp', 'fn')) == 500
        assert sum(p[key] for key in ('tp', 'tn', 'fp', 'fn')) == 12
        controls.append((description, ratio(s['tp'] + s['tn'], 500), ratio(p['tp'] + p['tn'], 12),
                         ratio(p['tp'], p['tp'] + p['fn']), ratio(p['tn'], p['tn'] + p['fp']),
                         ratio(p['first_block_agreement'], 12)))
    assert population[-1][2] == '168,180/168,180'
    return population, controls


def supplement_tables():
    rows = read(FEEDBACK)
    available = [r for r in rows if r['candidate_available']]
    passed = sum(r['same_candidate_correct'] for r in available)
    fixed = sum(r['repair_correct'] for r in available)
    false_rejections = sum(r['correct_candidate_blocked'] for r in available)
    assert (len(available), passed, fixed, false_rejections) == (19, 14, 3, 0)
    wrong = len(available) - passed
    repair = [('Submit as-is', ratio(passed, len(available)), DASH, DASH, DASH),
              ('Check and repair', ratio(passed - false_rejections + fixed, len(available)),
               ratio(sum(r['wrong_candidate_blocked'] for r in available), wrong),
               ratio(false_rejections, passed), ratio(fixed, sum(r['repair_attempted'] for r in available)))]
    public = read(EXTERNAL)['rows']
    foreign = []
    for method, title in METHODS.items():
        selected = [r for r in public if r['method'] == method]
        samples = [[r for r in selected if r['category'] == category] for category in STRATA[:-1]]
        foreign.append((title, ratio(sum(r['correct'] for r in selected), len(selected)),
                        *(ratio(sum(r['correct'] for r in group), len(group)) for group in samples),
                        sum(r['status'] == 'needs_user' for r in selected)))
    return repair, foreign


def sections():
    main, costs = main_tables()
    bpi, controls = bpi_tables()
    repair, foreign = supplement_tables()
    return [
        ('I', 'End-to-end results by request type',
         ('Request type', 'Method', 'Correct', 'Wrong\noutput', 'Awaiting\nreply', 'Gate\nrejected', 'Error /\nunknown',
          'F/H vs.\nDirect', 'Pairs\nexcluded', 'API\nresponses'), main, True,
         '30 authored cases, three methods, two repetitions (180 runs). F/H counts conversions from incorrect to correct and '
         'correct to incorrect versus Direct, paired by case and repetition. Errors or unresolved bounded comparisons remain in '
         'the correctness denominator and are excluded from F/H. Awaiting reply remains an unsuccessful end-to-end outcome.'),
        ('II', 'Model-call and latency cost',
         ('Method', 'Correct', 'API responses', 'Responses/run', 'Median (s)', 'P95 (s)'), costs, False,
         'API totals count saved responses, including responses received before a run error. Runtime is measured by the '
         'experiment script, including local scoring. P95 uses the nearest-rank definition.'),
        ('III', 'Paired check-and-repair on fixed initial edits',
         ('Policy', 'Correct output', 'Wrong edits flagged', 'Correct edits flagged', 'Successful repairs'), repair, False,
         '19 available initial edits. One additional run without an available candidate is outside this paired comparison.'),
        ('IV', 'BPI Challenge 2019 replay on the full eligible cohort',
         ('Three-way match', 'Policy', 'Correct / total', 'Valid\naccepted', 'Invalid\nrejected', 'Valid\nrejected', 'Invalid\naccepted'),
         bpi, True,
         '168,180 eligible purchase-order items from 251,734 source items. Each retained item has one goods receipt, one invoice '
         'receipt, and one clear-invoice event with distinct timestamps, after screening for matching flags and relevant reversals. '
         'Only the three-event order is evaluated. Figures are weighted by the number of items having each projected order.'),
        ('V', 'BPI sampled replay and exhaustive order tests',
         ('Policy', 'Real sample\ncorrect', 'Order tests\ncorrect', 'Valid tests\naccepted', 'Invalid tests\nrejected', 'First block\nagreement'),
         controls, False,
         'The sample contains 250 real items per matching category and is a subset of Table IV. The order tests cover all six '
         'permutations in each of two categories (12 separate rule probes). First-block agreement also requires the correct step.'),
        ('VI', 'Public DCR base-graph pilot',
         ('Method', 'Overall', 'Clear', 'Ambiguous', 'Conflict', 'Awaiting reply'), foreign, False,
         'Two full external base graphs, six researcher-authored change tasks and 18 runs. Simulated replies follow the same test '
         'protocol. Counts are descriptive.'),
    ]


def group_starts(rows, grouped):
    return {i for i, row in enumerate(rows) if grouped and i > 0 and row[0] != rows[i - 1][0]}


def make_pdf(tables):
    fonts = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    for name, filename, fallback in (('Paper', 'times.ttf', 'Times-Roman'),
                                      ('PaperBold', 'timesbd.ttf', 'Times-Bold')):
        font = fonts / filename
        pdfmetrics.registerFont(TTFont(name, str(font)) if font.exists()
                                else pdfmetrics.Font(name, fallback, 'WinAnsiEncoding'))
    pdfmetrics.registerFontFamily('Paper', normal='Paper', bold='PaperBold')
    doc = SimpleDocTemplate(str(HERE / 'dcr_paper_tables.pdf'), pagesize=letter,
                            rightMargin=34, leftMargin=34, topMargin=31, bottomMargin=31)
    styles = {
        'number': ParagraphStyle('number', fontName='Paper', fontSize=9.4, leading=11, alignment=TA_CENTER),
        'caption': ParagraphStyle('caption', fontName='PaperBold', fontSize=10.4, leading=12.5,
                                  alignment=TA_CENTER, spaceAfter=6),
        'note': ParagraphStyle('note', fontName='Paper', fontSize=8.6, leading=10.8, spaceBefore=6),
    }
    widths = [[60, 64, 49, 44, 55, 49, 52, 52, 46, 49], [94, 70, 91, 90, 80, 80],
              [126, 91, 103, 103, 90], [77, 101, 107, 64, 64, 64, 64],
              [111, 87, 84, 84, 84, 84], [120, 74, 75, 91, 75, 92]]
    story = []
    ink = HexColor('#1D2326')
    for index, (number, title, columns, rows, grouped, note) in enumerate(tables):
        if index == 3:
            story.append(PageBreak())
        story.extend([Paragraph('TABLE ' + number, styles['number']), Paragraph(title, styles['caption'])])
        groups = group_starts(rows, grouped)
        data = [columns] + [('' if grouped and i and i not in groups else row[0], *row[1:])
                            for i, row in enumerate(rows)]
        col_widths = [doc.width * value / sum(widths[index]) for value in widths[index]]
        grid = Table(data, colWidths=col_widths, hAlign='CENTER')
        grid.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Paper'), ('FONTNAME', (0, 0), (-1, 0), 'PaperBold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9.0), ('LEADING', (0, 0), (-1, -1), 9.8),
            ('ALIGN', (2 if grouped else 1, 0), (-1, -1), 'CENTER'), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 2.7), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.7),
            ('LEFTPADDING', (0, 0), (-1, -1), 5), ('RIGHTPADDING', (0, 0), (-1, -1), 5),
            ('LINEABOVE', (0, 0), (-1, 0), .95, ink), ('LINEBELOW', (0, 0), (-1, 0), .55, ink),
            ('LINEBELOW', (0, -1), (-1, -1), .95, ink),
            *(('LINEABOVE', (0, i + 1), (-1, i + 1), .35, ink) for i in sorted(groups)),
        ]))
        story.extend([grid, Paragraph(escape(note), styles['note']), Spacer(1, 20)])
    doc.build(story)


def make_html(tables):
    style = '''<!doctype html><html lang="en"><meta charset="utf-8"><title>DCR refinement experiment tables</title>
<style>body{max-width:67rem;margin:3rem auto;padding:0 1rem;color:#1d2326;font:16px/1.45 "Times New Roman",serif}
section{margin-bottom:2.3rem}h2{font-size:1.18rem;text-align:center;margin:.1rem 0 .5rem}header{text-align:center;font-size:.85rem}
table{border-collapse:collapse;width:100%;border-block:2px solid #222}th,td{padding:.42em .55em;text-align:center}
thead{border-bottom:1px solid #222}tbody tr.group td{border-top:1px solid #777}td.label,th.label{text-align:left}
p{font-size:.89rem;color:#424a50;margin:.5rem 0}a{color:#275d60}</style><body>'''
    parts = [style]
    for number, title, columns, rows, grouped, note in tables:
        parts.append(f'<section><header>TABLE {number}</header><h2>{escape(title)}</h2><table><thead><tr>')
        for i, cell in enumerate(columns):
            kind = ' class="label"' if i < (2 if grouped else 1) else ''
            parts.append(f'<th scope="col"{kind}>{escape(cell).replace(chr(10), "<br>")}</th>')
        parts.append('</tr></thead><tbody>')
        groups = group_starts(rows, grouped)
        for i, row in enumerate(rows):
            parts.append('<tr class="group">' if i in groups else '<tr>')
            for j, value in enumerate(row):
                if j == 0 and grouped and i and i not in groups:
                    value = ''
                kind = ' class="label"' if j < (2 if grouped else 1) else ''
                parts.append(f'<td{kind}>{escape(str(value))}</td>')
            parts.append('</tr>')
        parts.append(f'</tbody></table><p>{escape(note)}</p></section>')
    (HERE / 'dcr_paper_tables.html').write_text('\n'.join([*parts, '</body></html>']), encoding='utf-8')


def make_latex(tables):
    lines = ['% Insert into the manuscript. Requires booktabs.']
    for n, caption, columns, rows, grouped, note in tables:
        groups = group_starts(rows, grouped)
        label_columns = 2 if grouped else 1
        format_spec = 'l' * label_columns + 'c' * (len(columns) - label_columns)
        heading = ' & '.join(r'\shortstack{' + cell.replace('\n', r'\\') + '}' if '\n' in cell else cell
                             for cell in columns)
        lines += [r'\begin{table*}[t]', r'\caption{' + caption + '}', r'\label{tab:dcr-dec03-' + n.lower() + '}',
                  r'\centering\scriptsize', r'\begin{tabular}{' + format_spec + '}', r'\toprule',
                  heading + r' \\', r'\midrule']
        for i, row in enumerate(rows):
            if i in groups:
                lines.append(r'\midrule')
            values = list(row)
            if grouped and i and i not in groups:
                values[0] = ''
            lines.append(' & '.join('--' if v == DASH else str(v) for v in values) + r' \\')
        lines += [r'\bottomrule', r'\end{tabular}', r'\par\vspace{2pt}',
                  r'\parbox{0.96\linewidth}{\footnotesize ' + note + '}', r'\end{table*}', '']
    (HERE / 'dcr_paper_tables.tex').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    tables = sections()
    make_pdf(tables)
    make_html(tables)
    make_latex(tables)
