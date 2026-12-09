"""Bounded Step 3 development representations for 20 MIND and Amazon events."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from .preprocess import records
from .semantic import MODEL_NAME, NORMALIZE_EMBEDDINGS, join_text, load_model, require_runtime, save_json

VERSION = 1
TEXT_LIMIT = 1000
DEFAULT_INSTANCES = 20
DEFAULT_BATCH_SIZE = 8
MAX_INTERNAL_MINUTES = 19


def take_records(path, limit):
    result = []
    for row in records(path):
        result.append(row)
        if len(result) == limit:
            break
    return result


def collect_mind_text(news_path, required):
    found, lines = {}, 0
    for row in records(news_path):
        lines += 1
        item_id = row['news_id']
        if item_id in required and item_id not in found:
            found[item_id] = join_text([('Title', row.get('title')), ('Abstract', row.get('abstract'))])[:TEXT_LIMIT]
            if len(found) == len(required):
                break
    return found, {'news_lines_scanned': lines, 'requested_item_ids': len(required), 'matched_item_ids': len(found), 'unmatched_item_ids': len(required - set(found))}


def collect_amazon_text(metadata_path, required):
    found, checks = {}, Counter()
    with Path(metadata_path).open('r', encoding='utf-8') as stream:
        for line in stream:
            checks['metadata_lines_scanned'] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                checks['malformed_metadata_lines'] += 1
                continue
            if not isinstance(record, dict):
                checks['non_object_metadata_lines'] += 1
                continue
            item_id = record.get('parent_asin')
            if item_id not in required or item_id in found:
                continue
            found[item_id] = join_text([('Title', record.get('title')), ('Description', record.get('description')), ('Features', record.get('features')), ('Category', record.get('categories')), ('Brand', record.get('store'))])[:TEXT_LIMIT]
            if len(found) == len(required):
                checks['stopped_after_all_required_ids_found'] = 1
                break
    checks['requested_item_ids'] = len(required)
    checks['matched_item_ids'] = len(found)
    checks['unmatched_item_ids'] = len(required - set(found))
    return found, dict(checks)


def save_ids(path, ids):
    with Path(path).open('w', encoding='utf-8') as stream:
        for index, item_id in enumerate(ids):
            stream.write(json.dumps({'id': item_id, 'embedding_index': index}) + '\n')


def encode_items(text_by_id, output, encoder, deadline, batch_size):
    np, *_ = require_runtime()
    usable = [(item_id, text) for item_id, text in sorted(text_by_id.items()) if text]
    vectors, ids, timed_out = [], [], False
    for start in range(0, len(usable), batch_size):
        if time.monotonic() >= deadline:
            timed_out = True
            break
        batch = usable[start:start + batch_size]
        encoded = encoder.encode([text for _, text in batch], batch_size=batch_size, normalize_embeddings=NORMALIZE_EMBEDDINGS, show_progress_bar=False, convert_to_numpy=True)
        vectors.append(encoded.astype('float32', copy=False))
        ids.extend(item_id for item_id, _ in batch)
    matrix = np.concatenate(vectors, axis=0) if vectors else np.empty((0, 384), dtype='float32')
    np.save(output / 'item_embeddings.npy', matrix)
    save_ids(output / 'item_ids.jsonl', ids)
    return ids, matrix, {'text_items_found': len(text_by_id), 'empty_text_items': len(text_by_id) - len(usable), 'embedded_items': len(ids), 'dimension': int(matrix.shape[1]), 'deadline_reached_during_embedding': timed_out}


def build_users(rows, item_ids, matrix, output, fields):
    np, *_ = require_runtime()
    mapping = {item_id: index for index, item_id in enumerate(item_ids)}
    result = np.zeros((len(rows), int(matrix.shape[1])), dtype='float32')
    checks = Counter()
    with (output / 'instance_ids.jsonl').open('w', encoding='utf-8') as stream:
        for index, row in enumerate(rows):
            known = [mapping[item] for item in row['history'] if item in mapping]
            checks['history_items_total'] += len(row['history'])
            checks['history_items_with_embedding'] += len(known)
            checks['history_items_without_embedding'] += len(row['history']) - len(known)
            if known:
                vector = matrix[known].mean(axis=0)
                norm = float(np.linalg.norm(vector))
                if norm:
                    result[index] = vector / norm
            else:
                checks['zero_history_representations'] += 1
            stream.write(json.dumps({field: row[field] for field in fields} | {'embedding_index': index}) + '\n')
    np.save(output / 'user_embeddings.npy', result)
    checks['instances'] = len(rows)
    checks['dimension'] = int(result.shape[1])
    return dict(checks)


def run_dataset(name, rows, text_by_id, text_report, output, encoder, deadline, batch_size, fields):
    output.mkdir(parents=True, exist_ok=True)
    required = {item for row in rows for item in row['history']}
    with (output / 'unmatched_item_ids.jsonl').open('w', encoding='utf-8') as stream:
        for item_id in sorted(required - set(text_by_id)):
            stream.write(json.dumps({'id': item_id}) + '\n')
    ids, matrix, item_report = encode_items(text_by_id, output, encoder, deadline, batch_size)
    users = build_users(rows, ids, matrix, output, fields)
    report = {'dataset': name, 'instances_requested': len(rows), 'history_item_ids_required': len(required), 'text_collection': text_report, 'item_embeddings': item_report, 'user_embeddings': users, 'text_character_limit': TEXT_LIMIT, 'batch_size': batch_size, 'leakage_rule': 'Only available history IDs are selected and read. MIND candidates/click labels and Amazon target products are not read.', 'validation': {'id_mapping_rows': len(ids), 'embedding_rows': int(matrix.shape[0]), 'user_embedding_rows': users['instances'], 'mapping_matches_embeddings': len(ids) == int(matrix.shape[0])}}
    save_json(output / 'report.json', report)
    return report


def main(args):
    started = time.monotonic()
    deadline_minutes = min(args.deadline_minutes, MAX_INTERNAL_MINUTES)
    deadline = started + deadline_minutes * 60
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    existing_report = root / 'report.json'
    if existing_report.exists():
        existing = json.loads(existing_report.read_text(encoding='utf-8'))
        if (existing.get('status') == 'completed' and existing.get('model') == MODEL_NAME
                and existing.get('deadline_minutes') == deadline_minutes):
            print(f'Reusing completed bounded development cache: {root}')
            print(json.dumps(existing, indent=2))
            return 0
    root_report = {'version': VERSION, 'model': MODEL_NAME, 'model_loaded_from_cache_only': True, 'deadline_minutes': deadline_minutes, 'status': 'started'}
    try:
        _, encoder = load_model(args.model_cache, local_files_only=True)
    except Exception as exc:
        root_report.update(status='blocked_model_not_available_locally', error=f'{type(exc).__name__}: {exc}', elapsed_seconds=time.monotonic() - started)
        save_json(root / 'report.json', root_report)
        print(json.dumps(root_report, indent=2))
        return 2
    mind_rows = take_records(args.mind_processed / 'dev.jsonl', args.instances)
    mind_required = {item for row in mind_rows for item in row['history']}
    mind_text, mind_collection = collect_mind_text(args.mind_processed / 'news.jsonl', mind_required)
    mind = run_dataset('mind', mind_rows, mind_text, mind_collection, root / 'mind', encoder, deadline, args.batch_size, ('impression_id', 'user_id', 'timestamp'))
    amazon_rows = take_records(args.amazon_processed / 'valid.jsonl', args.instances)
    amazon_required = {item for row in amazon_rows for item in row['history']}
    amazon_text, amazon_collection = collect_amazon_text(args.metadata, amazon_required)
    amazon = run_dataset('amazon', amazon_rows, amazon_text, amazon_collection, root / 'amazon', encoder, deadline, args.batch_size, ('user_id', 'timestamp_ms'))
    elapsed = time.monotonic() - started
    timed_out = mind['item_embeddings']['deadline_reached_during_embedding'] or amazon['item_embeddings']['deadline_reached_during_embedding']
    root_report.update(status='deadline_reached_partial' if timed_out else 'completed', elapsed_seconds=elapsed, mind=mind, amazon=amazon)
    save_json(root / 'report.json', root_report)
    print(json.dumps(root_report, indent=2))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mind-processed', type=Path, default=Path('outputs/processed'))
    parser.add_argument('--amazon-processed', type=Path, default=Path('outputs/amazon/processed'))
    parser.add_argument('--metadata', type=Path, default=Path('data/Amazon/meta_Electronics.jsonl'))
    parser.add_argument('--model-cache', type=Path, default=Path('outputs/semantic/model_cache'))
    parser.add_argument('--output', type=Path, default=Path('outputs/semantic_development'))
    parser.add_argument('--instances', type=int, default=DEFAULT_INSTANCES)
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument('--deadline-minutes', type=int, default=15)
    args = parser.parse_args()
    if not 1 <= args.instances <= 20 or args.batch_size < 1 or args.deadline_minutes < 1:
        parser.error('--instances must be 1..20; batch size and deadline must be positive')
    raise SystemExit(main(args))
