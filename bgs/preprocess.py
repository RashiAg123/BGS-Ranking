"""Validate MIND-small and cache cleaned, auditable JSONL records."""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

VERSION = 1
NEWS_ID = re.compile(r'N\d+\Z')


def records(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def preprocess(data, output, force=False):
    paths = {f'{split}/{name}': data / f'MINDsmall_{split}' / name
             for split in ('train', 'dev') for name in ('news.tsv', 'behaviors.tsv')}
    signature = {'version': VERSION, 'sources': {key: fingerprint(p) for key, p in paths.items()}}
    manifest = output / 'manifest.json'
    required = ['news.jsonl', 'train.jsonl', 'dev.jsonl', 'statistics.json', 'issues.jsonl']
    if not force and manifest.exists() and all((output / p).exists() for p in required):
        if json.loads(manifest.read_text()) == signature:
            print(f'Reusing validated cache: {output}')
            return
    output.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)  # Incomplete runs cannot masquerade as valid caches.
    stats = {}
    news = {}
    with (output / 'issues.jsonl').open('w', encoding='utf-8') as issues:
        def issue(source, line, reason):
            issues.write(json.dumps({'source': source, 'line': line, 'reason': reason}) + '\n')

        for split in ('train', 'dev'):
            counts = Counter()
            source = f'{split}/news.tsv'
            with paths[source].open(encoding='utf-8') as stream:
                for number, line in enumerate(stream, 1):
                    counts['raw_rows'] += 1
                    fields = line.rstrip('\r\n').split('\t')
                    if len(fields) != 8 or not NEWS_ID.fullmatch(fields[0]):
                        counts['dropped_schema_rows'] += 1
                        issue(source, number, 'Expected 8 columns and valid news ID')
                        continue
                    counts['valid_rows'] += 1
                    if fields[0] in news:
                        counts['duplicate_ids'] += 1
                        if news[fields[0]] != fields:
                            counts['conflicting_ids'] += 1
                            issue(source, number, 'Conflicting news metadata; retained first row')
                    else:
                        news[fields[0]] = fields
            stats[source] = dict(counts)
        with (output / 'news.jsonl').open('w', encoding='utf-8') as dest:
            keys = ['news_id', 'category', 'subcategory', 'title', 'abstract', 'url',
                    'title_entities', 'abstract_entities']
            for fields in news.values():
                dest.write(json.dumps(dict(zip(keys, fields)), ensure_ascii=False) + '\n')
        for split in ('train', 'dev'):
            counts = Counter()
            seen, users, missing = set(), set(), set()
            earliest = latest = None
            source = f'{split}/behaviors.tsv'
            with paths[source].open(encoding='utf-8') as stream, (output / f'{split}.jsonl').open('w', encoding='utf-8') as dest:
                for number, line in enumerate(stream, 1):
                    counts['raw_rows'] += 1
                    fields = line.rstrip('\r\n').split('\t')
                    try:
                        if len(fields) != 5:
                            raise ValueError('Expected 5 columns')
                        impression, user, timestamp, history, candidates = fields
                        if not impression.isdigit() or not re.fullmatch(r'U\d+', user):
                            raise ValueError('Invalid impression/user ID')
                        timestamp = datetime.strptime(timestamp, '%m/%d/%Y %I:%M:%S %p').isoformat()
                        if impression in seen:
                            raise ValueError('Duplicate impression ID within split')
                        parsed = []
                        candidate_ids = set()
                        for token in candidates.split():
                            nid, label = token.rsplit('-', 1)
                            if not NEWS_ID.fullmatch(nid) or label not in ('0', '1') or nid in candidate_ids:
                                raise ValueError('Malformed/duplicate candidate; whole impression dropped')
                            candidate_ids.add(nid)
                            parsed.append([nid, int(label)])
                        if not parsed:
                            raise ValueError('Empty impression')
                    except ValueError as exc:
                        counts['dropped_rows'] += 1
                        issue(source, number, str(exc))
                        continue
                    cleaned_history = []
                    for nid in history.split():
                        if not NEWS_ID.fullmatch(nid):
                            counts['malformed_history_tokens_removed'] += 1
                            issue(source, number, 'Malformed history token removed')
                        elif nid not in cleaned_history:
                            cleaned_history.append(nid)
                        else:
                            counts['duplicate_history_tokens_removed'] += 1
                    absent_history = {nid for nid in cleaned_history if nid not in news}
                    absent_candidates = {nid for nid in candidate_ids if nid not in news}
                    missing.update(absent_history | absent_candidates)
                    counts['missing_news_history_occurrences'] += len(absent_history)
                    counts['missing_news_candidate_occurrences'] += len(absent_candidates)
                    counts['empty_histories'] += not cleaned_history
                    positives = sum(label for _, label in parsed)
                    counts['zero_positive_impressions'] += positives == 0
                    counts['clicked_candidates'] += positives
                    counts['non_clicked_candidates'] += len(parsed) - positives
                    counts['history_items'] += len(cleaned_history)
                    counts['history_candidate_overlap'] += len(set(cleaned_history) & candidate_ids)
                    counts['clean_rows'] += 1
                    seen.add(impression)
                    users.add(user)
                    earliest = min(earliest or timestamp, timestamp)
                    latest = max(latest or timestamp, timestamp)
                    dest.write(json.dumps({'impression_id': impression, 'user_id': user,
                                           'timestamp': timestamp, 'history': cleaned_history,
                                           'candidates': parsed}) + '\n')
            stats[source] = dict(counts, unique_users=len(users), earliest=earliest, latest=latest,
                                      missing_news_ids=sorted(missing))
            if not counts['clean_rows']:
                raise ValueError(f'No valid impressions in {source}')
    stats['unique_news'] = len(news)
    save_json(output / 'statistics.json', stats)
    save_json(manifest, signature)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, default=Path('outputs/processed'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    preprocess(args.data, args.output, args.force)
