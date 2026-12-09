"""Shared, cacheable utilities for Step 3 semantic representations."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


MODEL_NAME = 'sentence-transformers/all-MiniLM-L6-v2'
MODEL_MAX_SEQUENCE_LENGTH = 256
NORMALIZE_EMBEDDINGS = True
# 2,000 characters exceeds MiniLM's 256-token window for normal English text.
# Longer text would be tokenized but discarded by the model's sequence truncation.
TEXT_CHARACTER_LIMIT = 2000


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def source_identity(path):
    details = Path(path).stat()
    return {'size': details.st_size, 'modified_ns': details.st_mtime_ns}


def require_runtime():
    try:
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError('Install Step 3 dependencies with: .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt') from exc
    return np, torch, AutoTokenizer, AutoModel


class MiniLMEncoder:
    """Sentence-Transformer compatible mean pooling for the requested model."""
    def __init__(self, tokenizer, model, torch):
        self.tokenizer = tokenizer
        self.model = model
        self.torch = torch

    def encode(self, texts, batch_size, normalize_embeddings, show_progress_bar, convert_to_numpy):
        results = []
        self.model.eval()
        for start in range(0, len(texts), batch_size):
            encoded = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                     max_length=MODEL_MAX_SEQUENCE_LENGTH, return_tensors='pt')
            with self.torch.no_grad():
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded['attention_mask'].unsqueeze(-1).expand(hidden.size()).float()
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                if normalize_embeddings:
                    pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
            results.append(pooled.cpu().numpy())
        return __import__('numpy').concatenate(results, axis=0)


def load_model(cache_dir, local_files_only=False):
    np, torch, AutoTokenizer, AutoModel = require_runtime()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=str(cache_dir),
                                              local_files_only=local_files_only)
    model = AutoModel.from_pretrained(MODEL_NAME, cache_dir=str(cache_dir),
                                      local_files_only=local_files_only)
    return np, MiniLMEncoder(tokenizer, model, torch)


def text_parts(value):
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        parts = []
        for item in value:
            parts.extend(text_parts(item))
        return parts
    return []


def join_text(fields):
    """Use named fields so the encoder can distinguish product attributes."""
    parts = []
    for label, value in fields:
        cleaned = text_parts(value)
        if cleaned:
            parts.append(f'{label}: ' + ' '.join(cleaned))
    return '\n'.join(parts)[:TEXT_CHARACTER_LIMIT].strip()


def build_item_embeddings(items, ids_path, embeddings_path, model, batch_size):
    """Encode (id, text) pairs in batches and write an ID-to-row mapping."""
    np, *_ = require_runtime()
    usable = [(item_id, text) for item_id, text in items if text]
    empty_count = len(items) - len(usable)
    if not usable:
        raise ValueError('No usable item text was found')
    probe = model.encode([usable[0][1]], batch_size=1, normalize_embeddings=NORMALIZE_EMBEDDINGS,
                         show_progress_bar=False, convert_to_numpy=True)
    dimension = int(probe.shape[1])
    memory = np.lib.format.open_memmap(embeddings_path, mode='w+', dtype='float32', shape=(len(usable), dimension))
    with Path(ids_path).open('w', encoding='utf-8') as mapping:
        for start in range(0, len(usable), batch_size):
            batch = usable[start:start + batch_size]
            vectors = model.encode([text for _, text in batch], batch_size=batch_size,
                                   normalize_embeddings=NORMALIZE_EMBEDDINGS, show_progress_bar=False,
                                   convert_to_numpy=True)
            memory[start:start + len(batch)] = vectors.astype('float32', copy=False)
            for offset, (item_id, _) in enumerate(batch):
                mapping.write(json.dumps({'id': item_id, 'embedding_index': start + offset}) + '\n')
    memory.flush()
    return {'input_items': len(items), 'embedded_items': len(usable), 'empty_text_items': empty_count, 'dimension': dimension}


def read_mapping(path):
    mapping = {}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            record = json.loads(line)
            mapping[record['id']] = record['embedding_index']
    return mapping


def build_user_embeddings(rows, item_mapping, item_embeddings_path, instance_ids_path, user_embeddings_path, instance_fields):
    """Average only supplied history IDs. Targets/candidates are never read here."""
    np, *_ = require_runtime()
    rows = list(rows)
    vectors = np.load(item_embeddings_path, mmap_mode='r')
    dimension = int(vectors.shape[1])
    result = np.lib.format.open_memmap(user_embeddings_path, mode='w+', dtype='float32', shape=(len(rows), dimension))
    checks = Counter()
    with Path(instance_ids_path).open('w', encoding='utf-8') as mapping:
        for index, row in enumerate(rows):
            # Deliberately access only history. This function never receives a target/candidate argument.
            known = [item_mapping[item] for item in row['history'] if item in item_mapping]
            checks['history_items_total'] += len(row['history'])
            checks['history_items_with_embedding'] += len(known)
            checks['history_items_without_embedding'] += len(row['history']) - len(known)
            if known:
                user_vector = np.asarray(vectors[known], dtype='float32').mean(axis=0)
                norm = float(np.linalg.norm(user_vector))
                if norm:
                    user_vector /= norm
                result[index] = user_vector
            else:
                result[index] = 0
                checks['zero_history_representations'] += 1
            mapping.write(json.dumps({field: row[field] for field in instance_fields} | {'embedding_index': index}) + '\n')
    result.flush()
    checks['instances'] = len(rows)
    checks['dimension'] = dimension
    return dict(checks)


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def cache_ready(output, signature, required):
    manifest = Path(output) / 'manifest.json'
    return manifest.exists() and all((Path(output) / name).exists() for name in required) and json.loads(manifest.read_text(encoding='utf-8')) == signature
