"""Step 3 semantic product and user representations for Amazon Electronics."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path

from .preprocess import records
from .semantic import (MODEL_NAME, MODEL_MAX_SEQUENCE_LENGTH, NORMALIZE_EMBEDDINGS, TEXT_CHARACTER_LIMIT, build_item_embeddings,
                       build_user_embeddings, cache_ready, join_text, load_model, read_mapping, save_json,
                       source_identity)

VERSION = 1


def needed_product_ids(processed):
    needed = set()
    for split in ('train', 'valid', 'test'):
        for row in records(processed / f'{split}.jsonl'):
            needed.add(row['product_id'])
            needed.update(row['history'])
    return needed


def ids_digest(ids):
    digest = hashlib.sha256()
    for product_id in sorted(ids):
        digest.update(product_id.encode('utf-8'))
        digest.update(b'\0')
    return digest.hexdigest()


def collect_metadata(metadata_path, needed):
    """Read a large JSONL metadata file once and retain only requested products."""
    found = {}
    checks = Counter()
    with Path(metadata_path).open('r', encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            checks['metadata_lines'] += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                checks['malformed_metadata_lines'] += 1
                continue
            if not isinstance(record, dict):
                checks['non_object_metadata_lines'] += 1
                continue
            product_id = record.get('parent_asin')
            if not isinstance(product_id, str) or not product_id:
                checks['metadata_records_missing_parent_asin'] += 1
                continue
            if product_id not in needed:
                continue
            if product_id in found:
                checks['duplicate_matched_metadata_records'] += 1
                continue
            found[product_id] = join_text([
                ('Title', record.get('title')),
                ('Description', record.get('description')),
                ('Features', record.get('features')),
                ('Category', record.get('categories')),
                ('Brand', record.get('store')),  # The observed schema calls this store.
            ])
    checks['requested_product_ids'] = len(needed)
    checks['matched_product_ids'] = len(found)
    checks['unmatched_product_ids'] = len(needed - set(found))
    return found, dict(checks)


def run(processed, metadata, output, batch_size=64, max_products=0, max_events=0, force=False):
    metadata = Path(metadata)
    if not metadata.is_file():
        raise FileNotFoundError(f'Metadata file not found: {metadata}')
    source = json.loads((processed / 'manifest.json').read_text(encoding='utf-8'))
    needed = needed_product_ids(processed)
    if max_products:
        needed = set(sorted(needed)[:max_products])
    signature = {'version': VERSION, 'preprocessing': source, 'metadata': source_identity(metadata),
                 'needed_product_ids_sha256': ids_digest(needed), 'model': MODEL_NAME,
                 'max_sequence_length': MODEL_MAX_SEQUENCE_LENGTH, 'text_character_limit': TEXT_CHARACTER_LIMIT, 'normalize_embeddings': NORMALIZE_EMBEDDINGS,
                 'batch_size': batch_size, 'max_products': max_products, 'max_events': max_events,
                 'user_representation': 'L2-normalized mean of available history product embeddings'}
    required = ['product_ids.jsonl', 'product_embeddings.npy', 'valid_instance_ids.jsonl', 'valid_user_embeddings.npy',
                'test_instance_ids.jsonl', 'test_user_embeddings.npy', 'report.json']
    if not force and cache_ready(output, signature, required):
        print(f'Reusing Amazon semantic cache: {output}')
        print((output / 'report.json').read_text(encoding='utf-8'))
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / 'manifest.json').unlink(missing_ok=True)
    matched, metadata_report = collect_metadata(metadata, needed)
    np, model = load_model(Path('outputs/semantic/model_cache'))
    items = [(product_id, matched[product_id]) for product_id in sorted(matched)]
    item_report = build_item_embeddings(items, output / 'product_ids.jsonl', output / 'product_embeddings.npy', model, batch_size)
    mapping = read_mapping(output / 'product_ids.jsonl')
    valid_rows = itertools.islice(records(processed / 'valid.jsonl'), max_events or None)
    valid_user_report = build_user_embeddings(valid_rows, mapping, output / 'product_embeddings.npy',
                                              output / 'valid_instance_ids.jsonl', output / 'valid_user_embeddings.npy',
                                              ('user_id', 'timestamp_ms'))
    test_rows = itertools.islice(records(processed / 'test.jsonl'), max_events or None)
    test_user_report = build_user_embeddings(test_rows, mapping, output / 'product_embeddings.npy',
                                             output / 'test_instance_ids.jsonl', output / 'test_user_embeddings.npy',
                                             ('user_id', 'timestamp_ms'))
    report = {'model': MODEL_NAME,
              'product_text': 'Title, Description, Features, Category, and store used as brand when available',
              'metadata': metadata_report, 'product_embeddings': item_report,
              'valid_user_embeddings': valid_user_report, 'test_user_embeddings': test_user_report,
              'leakage_rule': 'Each representation reads only its cleaned history field; target product IDs are not read by the representation builder.',
              'validation': {'product_mapping_count': len(mapping), 'embedding_rows': int(np.load(output / 'product_embeddings.npy', mmap_mode='r').shape[0]),
                             'valid_embedding_rows': int(np.load(output / 'valid_user_embeddings.npy', mmap_mode='r').shape[0]),
                             'test_embedding_rows': int(np.load(output / 'test_user_embeddings.npy', mmap_mode='r').shape[0])}}
    save_json(output / 'report.json', report)
    save_json(output / 'manifest.json', signature)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=Path('outputs/amazon/processed'))
    parser.add_argument('--metadata', type=Path, default=Path('data/Amazon/meta_Electronics.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('outputs/semantic/amazon'))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-products', type=int, default=0, help='Verification cap; 0 embeds every needed product')
    parser.add_argument('--max-events', type=int, default=0, help='Verification cap; 0 represents every valid/test event')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    run(args.processed, args.metadata, args.output, args.batch_size, args.max_products, args.max_events, args.force)
