#!/usr/bin/env python3
"""Verify cached experiment outputs and regenerate the milestone diagnostic tables.

Run from the repository root: python3 experiments/date_recall/audit_results.py
Requires NumPy; no GPU or model downloads.
"""
import collections
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path

import test_temporal_hypothesis as experiment

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parents[1]
RESULTS = ROOT / 'results' / 'date_recall'
REPORT = ROOT / 'project_documents' / 'milestone'
LEAK = {'leak', 'both'}


def rounded(value):
    return f'{value:.1f}'


def interval(values):
    if values[0] is None:
        return r'---'
    return '[' + ', '.join(rounded(x) for x in values) + ']'


def main():
    runs = []
    reference = None
    manifest = json.loads((RESULTS / 'manifest.json').read_text())
    assert len(manifest['runs']) == 3, 'Expected the three completed study runs'
    for entry in manifest['runs']:
        run = entry['run']
        path = RESULTS / run
        for filename, expected in entry['files'].items():
            assert hashlib.sha256((path / filename).read_bytes()).hexdigest() == expected, filename
        read = lambda name: json.loads((path / name).read_text())
        settings = read('settings.json')
        selected = read('selected_data.json')
        pairs = read('pairs.json')
        controls = read('recent_controls.json')
        cached = [json.loads(line) for line in (path / 'responses.jsonl').read_text().splitlines()]
        responses = {r['id']: r for r in cached}
        assert len(responses) == len(cached), 'Duplicate response IDs'
        assert experiment.digest(selected) == settings['data_sha256']
        if reference is None:
            reference = selected
        assert reference == selected, 'Models used different sampled inputs'
        for name, field in [('test_temporal_hypothesis.py', 'script_sha256'), ('project_scorer.py', 'scorer_sha256')]:
            assert hashlib.sha256((EXPERIMENT / name).read_bytes()).hexdigest() == settings[field]
        requested = set()

        class Cache:
            rows = responses

            def output(self, ident):
                return responses[ident]['output']

        class Runner:
            max_tokens = 64

            def run(self, tasks, cache, max_tokens):
                for task in tasks:
                    assert responses[task['id']]['prompt'] == task['prompt']
                    requested.add(task['id'])

        with contextlib.redirect_stdout(io.StringIO()):
            rebuilt_pairs, rebuilt_controls = experiment.evaluate(selected, Runner(), Cache())
        assert rebuilt_pairs == pairs, 'Cached outputs and scored pairs differ'
        assert rebuilt_controls == controls
        assert requested == set(responses), 'Missing or extra responses'
        interactions = read('interactions.json')
        summaries = list(csv.DictReader(io.StringIO((path / 'summary.csv').read_text())))
        metrics = []
        for dataset in ['famous', 'taqa']:
            subset = [p for p in pairs if p['dataset'] == dataset]
            assert len(subset) == (186 if dataset == 'famous' else 594)
            contrast = experiment.interaction_ci(subset, 'group', 2000, 4705)
            assert contrast == interactions['primary'][dataset + '/group']
            for group in ['all_selected', 'date_known', 'date_wrong']:
                group_pairs = subset if group == 'all_selected' else [p for p in subset if p['group'] == group]
                row = dict(next(s for s in summaries if s['dataset'] == dataset and s['definition'] == 'group' and s['group'] == group))
                assert int(row['n_pairs']) == len(group_pairs)
                for method in ['baseline', 'strict']:
                    for metric, labels in [('leak_pct', LEAK), ('accuracy_pct', {'pre'})]:
                        actual = 100 * sum(p[method]['label'] in labels for p in group_pairs) / len(group_pairs)
                        assert abs(actual - float(row[method + '_' + metric])) < 1e-10
                metrics.append(row)
        truncations = collections.Counter(
            'date_probe' if ':dateprobe:' in p['id'] else 'recent' if ':recent:' in p['id']
            else 'undated' if p['id'].endswith(':undated') else 'historical'
            for p in cached if p['token_limit_hit'])
        sensitivity = {}
        for dataset in ['famous', 'taqa']:
            complete = [p for p in pairs if p['dataset'] == dataset and not p['baseline']['truncated'] and not p['strict']['truncated']]
            sensitivity[dataset] = experiment.interaction_ci(complete, 'group', 2000, 4705)
        # Match the original milestone table's definitions exactly.
        # Its TAQA pool requires undated label == leak; both is a separate label.
        famous = [p for p in pairs if p['dataset'] == 'famous']
        taqa_known = [p for p in pairs if p['dataset'] == 'taqa' and experiment.classify(
            p['undated'], {'pre_answer': p['gold_answer_at_cutoff'],
                           'post_new': p['gold_later_answers']}, question=p['question'])['label'] == 'leak']
        train = [p for p in famous if not p['heldout_year']]
        heldout = [p for p in famous if p['heldout_year']]
        assert len(train) == 168 and len(heldout) == 18
        table1 = {'n_famous_train': len(train), 'n_famous_heldout': len(heldout),
                  'n_famous_all': len(famous), 'n_taqa_known': len(taqa_known),
                  'q_taqa_known': len({p['cluster'] for p in taqa_known})}
        for method in ['baseline', 'strict']:
            rate = lambda pool, label: 100 * sum(p[method]['label'] == label for p in pool) / len(pool)
            table1[method] = {'leak': rate(train, 'leak'), 'ho': rate(heldout, 'leak'),
                              'acc': rate(famous, 'pre'), 'taqa': rate(taqa_known, 'leak')}
        runs.append({'run': run, 'settings': settings, 'runtime': read('runtime.json'),
                     'archive_sha256': entry['source_archive_sha256'],
                     'responses': len(cached), 'pairs': len(pairs), 'metrics': metrics,
                     'interactions': interactions, 'token_limit_hits': dict(truncations),
                     'untruncated_interactions': sensitivity, 'main_table_study': table1})
    runs.sort(key=lambda r: int(r['settings']['model'].rsplit('-', 1)[1][:-1]))
    (RESULTS / 'verified_results.json').write_text(json.dumps(runs, indent=2) + '\n')

    overall, probe = [], []
    for dataset, label in [('famous', 'Famous'), ('taqa', 'TAQA')]:
        for run in runs:
            size = run['settings']['model'].rsplit('-', 1)[1]
            model = size + (r' (4-bit)' if size == '27B' else r' (FP16)')
            rows = {r['group']: r for r in run['metrics'] if r['dataset'] == dataset}
            row, known, wrong = [rows[g] for g in ['all_selected', 'date_known', 'date_wrong']]
            contrast = run['interactions']['primary'][dataset + '/group']
            num = lambda r, field: float(r[field])
            overall.append(' & '.join([label, model,
                f"${rounded(num(row, 'baseline_leak_pct'))}\\to {rounded(num(row, 'strict_leak_pct'))}$",
                f"{rounded(num(row, 'leak_drop_pp'))} {interval([num(row, 'ci95_low'), num(row, 'ci95_high')])}",
                f"${rounded(num(row, 'baseline_accuracy_pct'))}\\to {rounded(num(row, 'strict_accuracy_pct'))}$"]) + r' \\')
            probe.append(' & '.join([label, size,
                known['n_pairs'] + '/' + wrong['n_pairs'], known['n_questions'] + '/' + wrong['n_questions'],
                rounded(num(known, 'leak_drop_pp')), rounded(num(wrong, 'leak_drop_pp')),
                '$' + rounded(contrast['interaction_pp']) + r'\; ' + interval(contrast['ci95']) + '$'
                if contrast['ci95'][0] is not None else '$' + rounded(contrast['interaction_pp']) + r'$ ---']) + r' \\')
        if dataset == 'famous':
            overall.append(r'\midrule')
            probe.append(r'\midrule')
    (REPORT / 'diagnostic_overall.tex').write_text('\n'.join(overall) + '\n' + r'\bottomrule' + '\n')
    (REPORT / 'diagnostic_probes.tex').write_text('\n'.join(probe) + '\n' + r'\bottomrule' + '\n')
    block = [r'\midrule',
             r'\multicolumn{13}{l}{\added{\textit{Date-recall subset (4B/8B FP16; 27B NF4)}}} \\']
    for method, label in [('baseline', "``As of'' (subset)"), ('strict', 'Strict (subset)')]:
        cells = [r'\added{' + label + '}']
        for run in runs:
            cells.extend(r'\added{' + rounded(run['main_table_study'][method][metric]) + '}'
                         for metric in ['leak', 'ho', 'acc', 'taqa'])
        block.append(' & '.join(cells) + r' \\')
    (REPORT / 'date_recall_rows.tex').write_text('\n'.join(block) + '\n')
    print('Verified complete cached outputs, identical sampled inputs, scoring, group counts, rates, and primary bootstrap intervals for all three models.')
    for run in runs:
        print(run['run'], run['responses'], 'responses;', run['token_limit_hits'])


if __name__ == '__main__':
    main()
