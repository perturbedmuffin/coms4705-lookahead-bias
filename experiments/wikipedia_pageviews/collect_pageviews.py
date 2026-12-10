#!/usr/bin/env python3
"""Collect fixed-month English Wikipedia pageviews for the COMS4705 question sets."""
import argparse
import bisect
import calendar
import csv
import datetime as dt
import json
import re
import statistics
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
ACTION = 'https://en.wikipedia.org/w/api.php'
REST = 'https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user'


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def dates_for(month):
    first = dt.date.fromisoformat(month + '-01')
    return [first.replace(day=i) for i in range(1, calendar.monthrange(first.year, first.month)[1] + 1)]


def article_url(title):
    return 'https://en.wikipedia.org/wiki/' + quote(title.replace(' ', '_'), safe='/()')


def metric_url(title, dates):
    encoded = quote(title.replace(' ', '_'), safe='')
    return f'{REST}/{encoded}/monthly/{dates[0]:%Y%m%d}/{dates[-1]:%Y%m%d}'


class Wikimedia:
    def __init__(self, contact):
        self.agent = f'COMS4705PageviewStudy/1.0 ({contact})'
        self.last_request = 0.0

    def get(self, url, *, accept_missing=False):
        for attempt in range(5):
            time.sleep(max(0, 0.5 - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            request = Request(url, headers={'User-Agent': self.agent, 'Accept': 'application/json'})
            try:
                with urlopen(request, timeout=25) as response:
                    data = json.load(response)
                if 'error' in data:
                    error = data['error']
                    if error['code'] in {'maxlag', 'ratelimited', 'readonly'}:
                        time.sleep(min(60, 5 * 2**attempt))
                        continue
                    raise RuntimeError(error)
                return data
            except HTTPError as error:
                if error.code == 404 and accept_missing:
                    return None
                if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise
                retry = error.headers.get('Retry-After', '')
                time.sleep(int(retry) if retry.isdigit() else min(60, 5 * 2**attempt))
            except (URLError, TimeoutError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
        raise RuntimeError(f'Wikimedia did not complete the request: {url}')

    def page_details(self, titles, with_daily):
        props = 'pageprops|pageviews' if with_daily else 'pageprops'
        params = dict(action='query', prop=props, ppprop='disambiguation', maxlag='5',
                      redirects='1', format='json', formatversion='2', titles='|'.join(titles))
        if with_daily:
            params['pvipdays'] = '60'
        pages, normalized, redirects = {}, {}, {}
        continuation = {}
        while True:
            data = self.get(ACTION + '?' + urlencode({**params, **continuation}))
            result = data['query']
            normalized.update((r['from'], r['to']) for r in result.get('normalized', []))
            redirects.update((r['from'], r) for r in result.get('redirects', []))
            for page in result.get('pages', []):
                pages.setdefault(page['title'], {}).update(page)
            continuation = data.get('continue')
            if not continuation:
                break
        return pages, normalized, redirects


def resolve(title, pages, normalized, redirects):
    canonical = normalized.get(title, title)
    fragment = ''
    visited = set()
    while canonical in redirects and canonical not in visited:
        visited.add(canonical)
        redirect = redirects[canonical]
        canonical = redirect['to']
        fragment = redirect.get('tofragment', fragment)
    page = pages.get(canonical)
    if page is None or page.get('missing') or page.get('invalid') or page.get('ns') != 0:
        return {'canonical_title': '', 'canonical_url': '', 'page_id': '',
                'mapping_status': 'missing or invalid', 'redirect_section': '', 'page': None}
    status = ('disambiguation' if 'disambiguation' in page.get('pageprops', {}) else
              'redirect to section' if fragment else 'redirect' if visited else 'article')
    return {'canonical_title': canonical, 'canonical_url': article_url(canonical), 'page_id': page['pageid'],
            'mapping_status': status, 'redirect_section': fragment, 'page': page}


def get_views(wiki, page, dates):
    daily = page.get('pageviews') or {}
    counts = [daily.get(day.isoformat()) for day in dates]
    url = metric_url(page['title'], dates)
    if all(isinstance(n, int) for n in counts):
        return {'views': sum(counts), 'views_status': 'complete daily sum', 'traffic_source': ACTION,
                'monthly_api_url': url}
    payload = wiki.get(url, accept_missing=True)
    target = dates[0].strftime('%Y%m%d') + '00'
    for month in (payload or {}).get('items', []):
        if month.get('timestamp') == target and isinstance(month.get('views'), int):
            return {'views': month['views'], 'views_status': 'monthly total', 'traffic_source': url,
                    'monthly_api_url': url}
    return {'views': None, 'views_status': 'unavailable', 'traffic_source': url, 'monthly_api_url': url}


def collect(wiki, names, dates, out):
    out.mkdir(parents=True, exist_ok=True)
    cache_path = out / 'article_lookup.jsonl'
    cache = {}
    canonical_metrics = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            cache[row['candidate_title']] = row
            if row['page_id'] and row['views'] is not None:
                canonical_metrics[row['page_id']] = {k: row[k] for k in ('views', 'views_status', 'traffic_source', 'monthly_api_url')}
    with_daily = (dt.datetime.now(dt.timezone.utc).date() - dates[0]).days < 59
    remaining = sorted(set(names) - cache.keys())
    batch_size = 10 if with_daily else 40
    with cache_path.open('a', encoding='utf-8') as log:
        for offset in range(0, len(remaining), batch_size):
            titles = remaining[offset:offset+batch_size]
            details = wiki.page_details(titles, with_daily)
            for title in titles:
                row = resolve(title, *details)
                page = row.pop('page')
                if page is None or row['mapping_status'] == 'disambiguation':
                    metrics = {'views': None, 'views_status': 'mapping needs review', 'traffic_source': '', 'monthly_api_url': ''}
                else:
                    if row['page_id'] not in canonical_metrics:
                        canonical_metrics[row['page_id']] = get_views(wiki, page, dates)
                    metrics = canonical_metrics[row['page_id']]
                row = {'candidate_title': title, **row, **metrics}
                cache[title] = row
                log.write(json.dumps(row, ensure_ascii=False) + '\n')
                log.flush()
            if offset == 0 or (offset // batch_size + 1) % 10 == 0 or offset+batch_size >= len(remaining):
                print(f'Resolved {min(offset+batch_size, len(remaining)):,}/{len(remaining):,} remaining titles', flush=True)
    return cache


def summarize(rows, dataset):
    group = [r for r in rows if r['dataset'] == dataset]
    valid = [r for r in group if r['views'] is not None]
    counts = sorted(r['views'] for r in valid)
    by_page = {r['page_id']: r['views'] for r in valid}
    return counts, dict(dataset=dataset, questions=len(group), ranked_questions=len(valid),
                        ranked_articles=len(by_page), question_median=statistics.median(counts) if counts else None,
                        article_median=statistics.median(by_page.values()) if by_page else None)


def publish(rows, cache, out, scope, dates):
    articles = [cache[title] for title in sorted({r['candidate_title'] for r in rows})]
    results = [{**r, **cache[r['candidate_title']]} for r in rows]
    counts = {g: sorted(r['views'] for r in results if r['dataset'] == g and r['views'] is not None)
              for g in ('famous', 'taqa')}
    all_counts = sorted(counts['famous'] + counts['taqa'])
    for row in results:
        v = row['views']
        row['rank_in_dataset'] = None if v is None else len(counts[row['dataset']]) - bisect.bisect_right(counts[row['dataset']], v) + 1
        row['rank_combined'] = None if v is None else len(all_counts) - bisect.bisect_right(all_counts, v) + 1
    results.sort(key=lambda r: (r['dataset'], r['views'] is None, -(r['views'] or 0), r['question_id']))
    f, f_summary = summarize(results, 'famous')
    t, t_summary = summarize(results, 'taqa')
    superiority = (sum((bisect.bisect_left(t, x) + bisect.bisect_right(t, x)) / 2 for x in f) / (len(f) * len(t))) if f and t else None
    write_csv(out / f'{scope}_question_rankings.csv', results)
    write_csv(out / f'{scope}_article_views.csv', articles)
    summary = dict(start=dates[0].isoformat(), end=dates[-1].isoformat(), groups=[f_summary, t_summary],
                   probability_famous_question_outranks_taqa_half_credit_for_ties=superiority)
    (out / f'{scope}_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


def main():
    now = dt.datetime.now(dt.timezone.utc).date()
    last_month = (now.replace(day=1) - dt.timedelta(days=1)).strftime('%Y-%m')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contact', required=True, help='Email address or public contact URL for Wikimedia User-Agent.')
    parser.add_argument('--month', default=last_month, help='Complete UTC calendar month, YYYY-MM.')
    parser.add_argument('--scope', choices=['date-recall', 'scored-test', 'all'], default='date-recall')
    parser.add_argument('--output', type=Path, default=HERE / 'snapshots')
    args = parser.parse_args()
    if not re.fullmatch(r'\d{4}-\d{2}', args.month):
        parser.error('--month must be YYYY-MM')
    try:
        dates = dates_for(args.month)
    except ValueError as invalid:
        parser.error(str(invalid))
    if dates[-1] >= now or dates[0] < dt.date(2015, 7, 1):
        parser.error('--month must be a complete calendar month from July 2015 onward')
    rows = read_csv(HERE / 'question_article_candidates.csv')
    if args.scope != 'all':
        flag = 'date_recall' if args.scope == 'date-recall' else 'scored_test'
        rows = [r for r in rows if r[flag] == 'yes']
    out = args.output / args.month
    cache = collect(Wikimedia(args.contact), [r['candidate_title'] for r in rows], dates, out)
    publish(rows, cache, out, args.scope, dates)


if __name__ == '__main__':
    main()
