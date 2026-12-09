"""Stream and validate Amazon Electronics interaction splits without metadata."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from .preprocess import save_json

VERSION = 1
EXPECTED_COLUMNS = ('user_id', 'parent_asin', 'rating', 'timestamp', 'history')
SPLITS = ('train', 'valid', 'test')


def input_paths(data):
    paths = {}
    for split in SPLITS:
        path = data / f'Electronics.{split}.csv'
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; metadata is intentionally not used')
        paths[split] = path
    return paths


def source_identity(path):
    """Fast cache identity for multi-gigabyte immutable source files."""
    details = path.stat()
    return {'size': details.st_size, 'modified_ns': details.st_mtime_ns}


def parse_row(row):
    if set(row) != set(EXPECTED_COLUMNS) or any(row[key] is None for key in EXPECTED_COLUMNS):
        raise ValueError(f'Expected CSV columns: {", ".join(EXPECTED_COLUMNS)}')
    user = row['user_id'].strip()
    product = row['parent_asin'].strip()
    if not user or not product or any(char.isspace() for char in user + product):
        raise ValueError('Blank or whitespace-containing user_id/parent_asin')
    try:
        rating = float(row['rating'])
        timestamp_ms = int(row['timestamp'])
    except (TypeError, ValueError) as exc:
        raise ValueError('rating must be numeric and timestamp must be integer milliseconds') from exc
    if not math.isfinite(rating) or timestamp_ms <= 0:
        raise ValueError('rating must be finite and timestamp must be positive')
    try:
        timestamp = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc).isoformat()
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError('timestamp is outside supported UTC range') from exc
    history = row['history'].strip().split()
    if any(not item or any(char.isspace() for char in item) for item in history):
        raise ValueError('Malformed history product ID')
    return {'user_id': user, 'product_id': product, 'rating': rating,
            'timestamp_ms': timestamp_ms, 'timestamp': timestamp, 'history': history}


def _connect(path):
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=OFF')
    db.execute('PRAGMA synchronous=OFF')
    db.execute('CREATE TABLE seen (split TEXT, user_id TEXT, product_id TEXT, timestamp_ms INTEGER, PRIMARY KEY (split, user_id, product_id, timestamp_ms))')
    db.execute('CREATE TABLE products (product_id TEXT PRIMARY KEY)')
    db.execute('CREATE TABLE history_products (product_id TEXT PRIMARY KEY)')
    return db


def preprocess(data, output, max_users=5000, force=False):
    """Write selected interactions as JSONL; max_users=0 means all valid train users."""
    if max_users < 0:
        raise ValueError('--max-users must be zero (all users) or positive')
    paths = input_paths(data)
    signature = {'version': VERSION, 'max_users': max_users,
                 'sources': {split: source_identity(path) for split, path in paths.items()}}
    manifest = output / 'manifest.json'
    required = [f'{split}.jsonl' for split in SPLITS] + ['statistics.json', 'issues.jsonl']
    if not force and manifest.exists() and all((output / name).exists() for name in required):
        if json.loads(manifest.read_text(encoding='utf-8')) == signature:
            print(f'Reusing validated Amazon cache: {output}')
            return
    output.mkdir(parents=True, exist_ok=True)
    manifest.unlink(missing_ok=True)
    database = output / '.preprocess_state.sqlite'
    database.unlink(missing_ok=True)
    selected_users = set()
    stats = {}
    db = None
    try:
        db = _connect(database)
        with (output / 'issues.jsonl').open('w', encoding='utf-8') as issues:
            def issue(split, line, reason):
                issues.write(json.dumps({'split': split, 'line': line, 'reason': reason}) + '\n')

            for split, path in paths.items():
                counts = Counter()
                unique_users = set()
                min_timestamp = max_timestamp = None
                with path.open('r', encoding='utf-8-sig', newline='') as source, (output / f'{split}.jsonl').open('w', encoding='utf-8') as destination:
                    reader = csv.DictReader(source)
                    if reader.fieldnames is None or tuple(reader.fieldnames) != EXPECTED_COLUMNS:
                        raise ValueError(f'{path.name} header is {reader.fieldnames!r}; expected {EXPECTED_COLUMNS!r}')
                    for line_number, row in enumerate(reader, 2):
                        counts['raw_rows'] += 1
                        try:
                            record = parse_row(row)
                        except ValueError as exc:
                            counts['malformed_rows'] += 1
                            issue(split, line_number, str(exc))
                            continue
                        counts['valid_rows'] += 1
                        if split == 'train' and (max_users == 0 or len(selected_users) < max_users):
                            selected_users.add(record['user_id'])
                        if record['user_id'] not in selected_users:
                            counts['valid_rows_excluded_by_subset'] += 1
                            continue
                        duplicate = db.execute('INSERT OR IGNORE INTO seen VALUES (?, ?, ?, ?)',
                                               (split, record['user_id'], record['product_id'], record['timestamp_ms'])).rowcount == 0
                        if duplicate:
                            counts['duplicate_rows_dropped'] += 1
                            issue(split, line_number, 'Duplicate selected interaction: split, user_id, parent_asin, timestamp')
                            continue
                        db.execute('INSERT OR IGNORE INTO products VALUES (?)', (record['product_id'],))
                        db.executemany('INSERT OR IGNORE INTO history_products VALUES (?)', ((item,) for item in record['history']))
                        counts['empty_histories'] += not record['history']
                        counts['history_items'] += len(record['history'])
                        counts['target_in_history'] += record['product_id'] in record['history']
                        counts['repeated_history_items'] += len(record['history']) - len(set(record['history']))
                        counts['clean_rows'] += 1
                        unique_users.add(record['user_id'])
                        min_timestamp = min(min_timestamp if min_timestamp is not None else record['timestamp_ms'], record['timestamp_ms'])
                        max_timestamp = max(max_timestamp if max_timestamp is not None else record['timestamp_ms'], record['timestamp_ms'])
                        destination.write(json.dumps(record, separators=(',', ':')) + '\n')
                db.commit()
                stats[split] = dict(counts, selected_unique_users=len(unique_users),
                                    earliest_timestamp_ms=min_timestamp, latest_timestamp_ms=max_timestamp,
                                    earliest_timestamp_utc=(datetime.fromtimestamp(min_timestamp / 1000, timezone.utc).isoformat() if min_timestamp else None),
                                    latest_timestamp_utc=(datetime.fromtimestamp(max_timestamp / 1000, timezone.utc).isoformat() if max_timestamp else None))
            missing_history = db.execute('SELECT COUNT(*) FROM history_products h LEFT JOIN products p ON p.product_id=h.product_id WHERE p.product_id IS NULL').fetchone()[0]
            stats['selection'] = {'max_users': max_users, 'method': 'First valid train users in file order; all of their train/valid/test rows are kept', 'selected_users': len(selected_users)}
            stats['product_checks'] = {'target_product_ids_in_selected_records': db.execute('SELECT COUNT(*) FROM products').fetchone()[0],
                                       'unique_history_product_ids': db.execute('SELECT COUNT(*) FROM history_products').fetchone()[0],
                                       'history_product_ids_not_seen_as_a_target_in_selected_records': missing_history}
            stats['chronology'] = {
                'train_before_valid': stats['train']['latest_timestamp_ms'] is not None and stats['valid']['earliest_timestamp_ms'] is not None and stats['train']['latest_timestamp_ms'] < stats['valid']['earliest_timestamp_ms'],
                'valid_before_test': stats['valid']['latest_timestamp_ms'] is not None and stats['test']['earliest_timestamp_ms'] is not None and stats['valid']['latest_timestamp_ms'] < stats['test']['earliest_timestamp_ms'],
                'note': 'Global split ranges can overlap across users. The baseline uses only source events strictly before each individual evaluation timestamp.'}
        save_json(output / 'statistics.json', stats)
        save_json(manifest, signature)
        print(json.dumps(stats, indent=2))
    finally:
        if db is not None:
            db.close()
        database.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/Amazon'))
    parser.add_argument('--output', type=Path, default=Path('outputs/amazon/processed'))
    parser.add_argument('--max-users', type=int, default=5000, help='0 keeps all users; default is a reproducible development subset')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    preprocess(args.data, args.output, args.max_users, args.force)
