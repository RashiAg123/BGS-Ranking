"""Step 3 semantic item and user representations for MIND-small."""
import argparse
import itertools
import json
from pathlib import Path

from .preprocess import records
from .semantic import (MODEL_NAME, MODEL_MAX_SEQUENCE_LENGTH, NORMALIZE_EMBEDDINGS, TEXT_CHARACTER_LIMIT, build_item_embeddings,
                       build_user_embeddings, cache_ready, join_text, load_model, read_mapping, save_json)

VERSION = 1


def run(processed, output, batch_size=64, max_items=0, max_events=0, force=False):
    source = json.loads((processed / 'manifest.json').read_text(encoding='utf-8'))
    signature = {'version': VERSION, 'preprocessing': source, 'model': MODEL_NAME,
                 'max_sequence_length': MODEL_MAX_SEQUENCE_LENGTH, 'text_character_limit': TEXT_CHARACTER_LIMIT, 'normalize_embeddings': NORMALIZE_EMBEDDINGS,
                 'batch_size': batch_size, 'max_items': max_items, 'max_events': max_events,
                 'user_representation': 'L2-normalized mean of available history item embeddings'}
    required = ['item_ids.jsonl', 'item_embeddings.npy', 'dev_instance_ids.jsonl', 'dev_user_embeddings.npy', 'report.json']
    if not force and cache_ready(output, signature, required):
        print(f'Reusing MIND semantic cache: {output}')
        print((output / 'report.json').read_text(encoding='utf-8'))
        return
    output.mkdir(parents=True, exist_ok=True)
    (output / 'manifest.json').unlink(missing_ok=True)
    items = []
    duplicate_ids = 0
    for row in records(processed / 'news.jsonl'):
        text = join_text([('Title', row['title']), ('Abstract', row['abstract'])])
        items.append((row['news_id'], text))
        if max_items and len(items) >= max_items:
            break
    np, model = load_model(Path('outputs/semantic/model_cache'))
    item_report = build_item_embeddings(items, output / 'item_ids.jsonl', output / 'item_embeddings.npy', model, batch_size)
    mapping = read_mapping(output / 'item_ids.jsonl')
    dev_rows = itertools.islice(records(processed / 'dev.jsonl'), max_events or None)
    user_report = build_user_embeddings(dev_rows, mapping, output / 'item_embeddings.npy',
                                        output / 'dev_instance_ids.jsonl', output / 'dev_user_embeddings.npy',
                                        ('impression_id', 'user_id', 'timestamp'))
    report = {'model': MODEL_NAME, 'item_text': 'Title and Abstract', 'item_embeddings': item_report,
              'dev_user_embeddings': user_report,
              'leakage_rule': 'Each representation reads only the cleaned dev history field; candidates and click labels are not read.',
              'validation': {'item_mapping_count': len(mapping), 'embedding_rows': int(np.load(output / 'item_embeddings.npy', mmap_mode='r').shape[0]),
                             'dev_embedding_rows': int(np.load(output / 'dev_user_embeddings.npy', mmap_mode='r').shape[0])}}
    save_json(output / 'report.json', report)
    save_json(output / 'manifest.json', signature)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed', type=Path, default=Path('outputs/processed'))
    parser.add_argument('--output', type=Path, default=Path('outputs/semantic/mind'))
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-items', type=int, default=0, help='Verification cap; 0 embeds every item')
    parser.add_argument('--max-events', type=int, default=0, help='Verification cap; 0 represents every dev event')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    run(args.processed, args.output, args.batch_size, args.max_items, args.max_events, args.force)
