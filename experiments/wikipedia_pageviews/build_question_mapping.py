#!/usr/bin/env python3
"""Build the question-to-Wikipedia candidate mapping from versioned repository inputs."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from unicodedata import normalize

from collect_pageviews import article_url, write_csv

HERE = Path(__file__).resolve().parent


def read_jsonl(path):
    reader = gzip.open if path.suffix == '.gz' else open
    with reader(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def recall_questions(repo):
    paths = sorted((repo / 'results/date_recall').glob('*/selected_data.json'))
    if not paths:
        raise ValueError('No date-recall selected_data.json files found')
    cohorts = []
    for path in paths:
        rows = json.loads(path.read_text(encoding='utf-8'))
        cohorts.append({(r['dataset'], r['id']): (r['question'], r['selected_years']) for r in rows})
    if any(cohort != cohorts[0] for cohort in cohorts[1:]):
        raise ValueError('The saved date-recall runs used different input cohorts')
    return cohorts[0]


def mapping_rows(repo):
    data = repo / 'data/lookahead'
    recall = recall_questions(repo)
    eval_ids = json.loads((data / 'eval_ids_test.json').read_text(encoding='utf-8'))
    # 18351 duplicates the Famous train question about New Zealand's prime minister.
    scored_taqa = (set(eval_ids['known']) | set(eval_ids['sample'])) - {18351}
    with (HERE / 'famous_titles.tsv').open(encoding='utf-8', newline='') as stream:
        overrides = {int(i): (t, scope) for i, t, scope in csv.reader(stream, delimiter='\t')}
    rows = []
    famous_entities = set()
    for dataset in ('famous', 'taqa'):
        for split in ('train', 'val', 'test'):
            prefix = 'famous_' if dataset == 'famous' else ''
            for r in read_jsonl(data / f'{prefix}{split}.jsonl.gz'):
                identifier = r['id']
                if dataset == 'famous':
                    famous_entities.add(r['entity'])
                    candidate, scope = overrides.get(identifier, (r['entity'], 'subject'))
                else:
                    candidate, scope = r['entity'], 'original TAQA source article'
                selected = (dataset, identifier) in recall
                scored = split == 'test' and (dataset == 'famous' or identifier in scored_taqa)
                rows.append(make_row(r, dataset, split, candidate, scope, selected, scored))
    for r in read_jsonl(data / 'famous_timelines.jsonl'):
        if r['entity'] not in famous_entities:
            rows.append(make_row(r, 'famous', 'source only', r['entity'], 'subject', False, False))
    keys = [(row['dataset'], row['question_id']) for row in rows if row['question_id'] is not None]
    if len(set(keys)) != len(keys) or set(recall) - set(keys):
        raise ValueError('Duplicate question IDs or unjoined date-recall questions')
    return rows


def make_row(row, dataset, split, candidate, scope, selected, scored):
    title = normalize('NFC', candidate).strip().replace('_', ' ')
    return dict(dataset=dataset, split=split, question_id=row.get('id'), question=row['question'],
                repo_entity=row['entity'], candidate_title=title, candidate_url=article_url(title),
                article_scope=scope, famous_type=row.get('type', ''),
                date_recall='yes' if selected else 'no', scored_test='yes' if scored else 'no')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=HERE.parents[1])
    parser.add_argument('--output', type=Path, default=HERE / 'question_article_candidates.csv')
    args = parser.parse_args()
    rows = mapping_rows(args.repo)
    write_csv(args.output, rows)
    print(f'Wrote {len(rows):,} candidate rows to {args.output}')


if __name__ == '__main__':
    main()
