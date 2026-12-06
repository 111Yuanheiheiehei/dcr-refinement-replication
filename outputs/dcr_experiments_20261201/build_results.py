"""Rebuild the paper figures and copyable tables from recorded experiment rows."""

from collections import Counter
from html import escape
import json
import math
import os
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor, white
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUTPUT = Path(__file__).resolve().parent
LEGACY = OUTPUT.parents[1] / 'dcr_refinement/results/three_arm_prompt_20261110T151646Z_d129e49b'
METHODS = {'direct_prompt': 'Direct', 'single': 'Single-agent', 'three_role': 'Three-role'}
CATEGORIES = ('clear', 'ambiguous', 'conflict')
INK = HexColor('#202A32')
MUTED = HexColor('#4C5C68')
LINE = HexColor('#C3CED3')
CELL = (HexColor('#EFF2F3'), HexColor('#AAC9C8'), HexColor('#24635F'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def aggregate_legacy():
    rows = read_json(LEGACY / 'summary.json')
    expected_cases = {category: sorted({r['case_id'] for r in rows if r['category'] == category})
                      for category in CATEGORIES}
    keys = Counter((r['case_id'], r['method'], r['repeat']) for r in rows)
    expected = Counter((case, method, repeat) for cases in expected_cases.values() for case in cases
                       for method in METHODS for repeat in (1, 2))
    if keys != expected or any(len(cases) != 10 for cases in expected_cases.values()):
        raise ValueError('Expected 30 cases with two repetitions for each of three methods')
    raw = Counter()
    for row in rows:
        raw[row['method']] += row['recorded_api_responses']
    cells = {(case, method): 0 for case, method, _ in keys}
    for row in rows:
        cells[row['case_id'], row['method']] += bool(row.get('submitted_correct'))
    cost = []
    for method, label in METHODS.items():
        batch = [row for row in rows if row['method'] == method]
        durations = sorted(row['seconds'] for row in batch)
        correct = sum(bool(row.get('submitted_correct')) for row in batch)
        cost.append((label, f'{correct}/{len(batch)}', raw[method], f'{median(durations):.2f}',
                     f'{durations[math.ceil(0.95 * len(batch)) - 1]:.2f}'))
    return expected_cases, cells, cost


def fonts():
    directory = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
    for name, filename, fallback in (('Paper', 'arial.ttf', 'Helvetica'),
                                      ('PaperBold', 'arialbd.ttf', 'Helvetica-Bold')):
        font = directory / filename
        pdfmetrics.registerFont(TTFont(name, str(font)) if font.exists()
                                else pdfmetrics.Font(name, fallback, 'WinAnsiEncoding'))


def label(pdf, x, y, words, size=9, bold=False, color=INK, align='left'):
    pdf.setFillColor(color)
    pdf.setFont('PaperBold' if bold else 'Paper', size)
    draw = {'left': pdf.drawString, 'center': pdf.drawCentredString, 'right': pdf.drawRightString}[align]
    draw(x, y, words)


def rule(pdf, x, y, end):
    pdf.setStrokeColor(LINE)
    pdf.setLineWidth(0.55)
    pdf.line(x, y, end, y)


def block(pdf, left, width, title, identifiers, scores, y=177, row_height=12.1, maximum=2):
    case_width = width * (0.17 if maximum == 2 else 0.22)
    cell_width = (width - case_width) / 3
    label(pdf, left, y + 40, title, 10.5, True)
    rule(pdf, left, y + 32, left + width)
    for i, method in enumerate(METHODS.values()):
        center = left + case_width + (i + 0.5) * cell_width
        label(pdf, center, y + 19, method, 7.0 if maximum == 2 else 7.8, True, align='center')
    for i, (case_id, case_label) in enumerate(identifiers):
        bottom = y - i * row_height
        label(pdf, left, bottom + 4, case_label, 7.9, color=MUTED)
        for j, method in enumerate(METHODS):
            count = scores[case_id, method]
            x = left + case_width + j * cell_width
            pdf.setFillColor(CELL[count * 2 // maximum])
            pdf.rect(x + 0.65, bottom, cell_width - 1.3, row_height - 1.05, fill=1, stroke=0)
            label(pdf, x + cell_width / 2, bottom + 3.45, str(count), 8.15,
                  bold=count == maximum, color=white if count == maximum else INK, align='center')
    base = y - (len(identifiers) - 1) * row_height
    rule(pdf, left, base - 6, left + width)


def legend(pdf, left, y, maximum):
    label(pdf, left, y + 1.15, 'Correct runs per case', 8.25, True)
    for count in range(maximum + 1):
        x = left + 99 + count * 26
        pdf.setFillColor(CELL[count * 2 // maximum])
        pdf.rect(x, y - 1, 10, 10, fill=1, stroke=0)
        label(pdf, x + 13, y + 1.15, str(count), 8.1, color=MUTED)


def make_main_figure(groups, scores):
    width, height = 510, 253
    pdf = Canvas(str(OUTPUT / 'main_case_heatmap.pdf'), pagesize=(width, height))
    pdf.setTitle('Correct refinements by case and method')
    label(pdf, 13, 233, 'Correct refinements by case and method', 12.5, True)
    for index, category in enumerate(CATEGORIES):
        cases = [(case, case.upper()) for case in groups[category]]
        block(pdf, 13 + index * 164, 156, category.title(), cases, scores, y=168)
    legend(pdf, 13, 22, 2)
    label(pdf, 497, 23.15, 'Two runs per method and case', 8, color=MUTED, align='right')
    pdf.save()


def make_external_figure(protocol, results):
    width, height = 510, 163
    pdf = Canvas(str(OUTPUT / 'public_base_outcomes.pdf'), pagesize=(width, height))
    pdf.setTitle('Refinement outcomes on public base graphs')
    label(pdf, 13, 144, 'Refinement outcomes on public base graphs', 12.5, True)
    scores = {(r['case_id'], r['method']): int(r['correct']) for r in results['rows']}
    for index, (source, title) in enumerate(((4, 'Expense handling'), (10, 'Design approval'))):
        codes = {case['category']: key for key, case in protocol['cases'].items() if case['source_id'] == source}
        block(pdf, 13 + index * 246, 238, title, [(codes[c], c.title()) for c in CATEGORIES],
              scores, y=86, row_height=14.5, maximum=1)
    legend(pdf, 13, 23, 1)
    label(pdf, 497, 24.15, 'One run per method and case', 8, color=MUTED, align='right')
    pdf.save()


def table(title, headings, rows):
    header = ''.join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = ''.join('<tr>' + f'<th scope="row">{escape(str(row[0]))}</th>' + ''.join(
        f'<td>{escape(str(value))}</td>' for value in row[1:]) + '</tr>' for row in rows)
    return f'<h2>{escape(title)}</h2><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'


def make_tables(cost, protocol, results):
    sections = [table('Table 1. Main experiment costs', (
        'Method', 'Correct / runs', 'API responses', 'Median (s)', 'P95 (s)'), cost),
        '<p>同一批 30 个案例，每种方法重复两次。耗时为实验脚本的逐次墙钟时间，包含本地评分。'
        'P95 使用最近秩法。API 响应数从逐文件日志重算，包含最终报错前已收到的 6 个三角色响应。</p>']
    if results:
        inventory = []
        for graph in protocol['screening']:
            if graph['screening'] != 'Included':
                continue
            source = graph['source_id']
            cases = {k: case for k, case in protocol['cases'].items() if case['source_id'] == source}
            counts = Counter(case['category'] for case in cases.values())
            title = Path(graph['source_path']).stem.split('_', 1)[1].replace('_', ' ')
            inventory.append((f'{source:02} {title}', 'Lindner and López-Acosta', 1, graph['events'], graph['relations'],
                              *(counts[c] for c in CATEGORIES), sum(r['case_id'] in cases for r in results['rows'])))
        totals = tuple(sum(row[i] for row in inventory) for i in range(2, 9))
        sections.append(table('Table 2. Public-base experiment composition',
                              ('Base graph', 'Source', 'Graphs', 'Events', 'Relations', 'Clear', 'Ambiguous', 'Conflict', 'Runs'),
                              inventory + [('Total', '', *totals)]))
        sections.append('<p>公开原图用于底图，变更需求和澄清回复为本次实验编写。'
                        '按主实验同样的 1,000 状态上限筛选原图。7 张达到上限，1 张的源文本与本地开发案例 040 重合。'
                        '每种方法在每个任务上运行一次。'
                        '<a href="https://github.com/lindner-jonas/discovery_DCR_from_Text">原始数据仓库</a></p>')
        scores = []
        for method, name in METHODS.items():
            selected = [row for row in results['rows'] if row['method'] == method]
            groups = {category: [row for row in selected if row['category'] == category] for category in CATEGORIES}
            failure = Counter(r['failure'] for r in selected if r['failure'])
            rates = [f'{sum(row["correct"] for row in group)}/{len(group)}' for group in [selected, *groups.values()]]
            reasons = ', '.join(f'{reason} ({count})' for reason, count in failure.most_common()) or 'No failures'
            scores.append((name, *rates, reasons))
        sections.append(table('Table 3. Public-base experiment outcomes',
                              ('Method', 'Overall', 'Clear', 'Ambiguous', 'Conflict', 'Recorded failure reasons'), scores))
        sections.append('<p>正确结果须提交完整图，通过受保护关系与回归检查，与参考图在有界比较下行为等价，'
                        '并通过预先固定的隐藏轨迹。交互方法首次提问后可收到一次预设答复。'
                        '运行错误与无法提交图的结果计入分母。每张底图各有三个任务，因此结果是小样本描述性比较。</p>')
    else:
        sections.append('<p>公开底图的方法运行仍在进行，当前页仅含主实验开销。</p>')
    page = '''<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>DCR refinement experiments</title>
<style>
body{color:#202a32;margin:3rem auto;padding:0 1.3rem;max-width:76rem;font:15px/1.55 Arial,sans-serif}
h1{font-size:1.8rem;margin-bottom:1.8rem}h2{font-size:1.14rem;margin:1.8rem 0 .45rem}
table{border-collapse:collapse;border-block:2px solid #202a32;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.55rem .6rem;vertical-align:top}thead th{border-bottom:1px solid #53636d}
tbody tr:nth-child(even){background:#f1f4f4}p{font-size:.89rem;color:#465762;max-width:68rem}
a{color:#24635f}@media print{body{margin:0;padding:0}tr{break-inside:avoid}}
</style><body><h1>DCR refinement experiments</h1>'''
    (OUTPUT / 'results_tables.html').write_text(page + '\n'.join(sections) + '</body></html>', encoding='utf-8')


def main():
    groups, scores, cost = aggregate_legacy()
    fonts()
    make_main_figure(groups, scores)
    protocol_path = OUTPUT / 'public_protocol.json'
    results_path = OUTPUT / 'public_results.json'
    protocol = read_json(protocol_path) if protocol_path.exists() else None
    results = read_json(results_path) if results_path.exists() else None
    if results:
        make_external_figure(protocol, results)
    make_tables(cost, protocol, results)
    print('Main costs:', cost)


if __name__ == '__main__':
    main()
