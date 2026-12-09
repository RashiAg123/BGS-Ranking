# Benefit-Gated Semantic Ranking — behavioral foundation

This project implements only MIND-small preprocessing and a behavioral ranking
baseline. No semantic embeddings, benefit predictor, or gate is implemented.
Python 3.10+ is sufficient; there are no third-party dependencies.

## Run

Run from the project root with the dataset at:

```
data/MINDsmall_train/{behaviors,news}.tsv
data/MINDsmall_dev/{behaviors,news}.tsv
```

```powershell
python -m bgs.preprocess
python -m bgs.baseline
python -m unittest discover -s tests -v
```

If Python is not on PATH, this machine's bundled interpreter works:

```powershell
$py = 'C:/Users/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
& $py -m bgs.preprocess
& $py -m bgs.baseline
& $py -m unittest discover -s tests -v
```

Re-running reuses cached outputs. Preprocessing hashes the four input files to
detect changes but does not parse unchanged data. Run preprocessing before the
baseline when raw data changes. Use `--force` on either command to rebuild that
stage. Cache versions in the modules must be bumped when implementation changes.
Generated files should not be edited manually. No serialized model is needed:
cached rankings are the baseline deliverable, and rebuilding uses cleaned data.

## Step 1: preprocessing

`bgs/preprocess.py` validates the official headerless 5-column behaviors and
8-column news schemas. It parses timestamps to ISO strings (the source provides
no timezone), splits histories and labeled impressions, and counts real records.
News metadata is retained for inspection; entity fields remain opaque strings.
They are not parsed or used by this baseline.

Outputs in `outputs/processed/`:

- `train.jsonl`, `dev.jsonl`: one validated impression per line, including history,
  timestamp and `[news_id, clicked]` candidates. Labels are ground truth only.
- `news.jsonl`: union of valid train/dev news records, keyed by ID.
- `statistics.json`: actual counts, time ranges, missing IDs and empty histories.
- `issues.jsonl`: source and line number for dropped/modified malformed records.
- `manifest.json`: source SHA-256 hashes and preprocessing version for caching.

Invalid schema, IDs, timestamps, empty impressions, malformed candidates and
duplicate candidates cause the entire behavior row to be dropped. Duplicate
impression IDs are rejected within each split; IDs may overlap across splits.
Invalid history tokens are removed; repeated history IDs are deduplicated in
first-seen order. Empty histories are retained. Missing news metadata does not
remove otherwise valid IDs: behavioral IDs need no article text. Missing IDs are
reported separately for histories and candidates. Duplicate news metadata keeps
the first record (train first), and conflicts are logged. No synthetic labels or
histories are introduced.

Verification: inspect the statistics and issues file. For each split,
`raw_rows = clean_rows + dropped_rows` (absent counters mean zero). Candidate
counts equal clicked plus non-clicked counts. Tests cover malformed rows,
duplicate history removal, missing IDs and empty histories.

## Step 2: behavioral ranking Rb

`bgs/baseline.py` fits a binary news-by-user interaction representation from
**training histories only**, using rows strictly earlier than the earliest dev
impression. Repeated user-item observations count once. Each item's vector is
L2-normalized; a user's representation is the mean of the known item vectors in
that impression's supplied history. Candidate score is its dot product with
that mean, equivalently mean item-to-history cosine similarity:

```
similarity(i,j) = |training_users(i) intersect training_users(j)|
                  / sqrt(|training_users(i)| * |training_users(j)|)
score(candidate, history) = mean(similarity(candidate, h) for known h in history)
```

Unknown history items are omitted from the mean. Unknown candidates and users
with no known history get zero scores. All ties use ascending news ID, never
labels or original candidate position. History items that are candidates remain
eligible, since removing supplied candidates changes the evaluation task.
Cosines are computed lazily with a bounded in-memory cache. No neural training
or hyperparameter search is performed.

Outputs in `outputs/baseline/`:

- `rb_dev.csv`: all dev candidates, sorted within each impression, with
  `user_id, impression_id, news_id, behavioral_score, behavioral_rank, clicked`.
  Ranks start at 1; scores are similarities, not click probabilities.
- `metrics.json`: Recall@5/10, MRR@5/10, NDCG@5/10 plus coverage and temporal checks.
- `manifest.json`: baseline version and preprocessing provenance for reuse.

Evaluation is on dev only. Recall@K divides retrieved clicks by **all** clicks
in the impression. MRR@K uses the first click within K, otherwise zero. NDCG@K
uses binary gains, log2(rank+1) discounts and the ideal ranking of the same
impression. Short lists use all available positions. Metrics are macro-averaged
over every dev impression; lists with no positives contribute zero and are
counted in the report. These truncated metrics are not the untruncated MIND
leaderboard metrics. The dev set is an evaluation set here, not an untouched
test set after future tuning.

Temporal protection: neither training nor dev impression labels enter model
construction or scoring. The frozen item model excludes training snapshots at
or after dev begins, and dev interactions never update it. Each dev impression
uses only its own supplied history. MIND histories contain no per-click
timestamps, so their pre-impression status relies on the dataset contract and
cannot be independently established from these files. The union news catalog
is used only for missing-metadata checks, never scoring.

Verification: the report checks the latest training timestamp is strictly before
dev starts and scores are finite. `tests/test_pipeline.py` verifies hand-computed
metrics, cold starts, caching, and score invariance when labels and future
training histories change. Only dev rankings are exported: using the frozen
training model to report train metrics would risk within-train temporal leakage.

## Files

`bgs/preprocess.py` handles data, `bgs/baseline.py` handles ranking,
`bgs/metrics.py` handles evaluation, and `tests/test_pipeline.py` holds checks.
All generated artifacts live under `outputs/`; raw files are never modified.

## Amazon Electronics: Steps 1 and 2

Amazon is kept separate from MIND because it has interaction events instead of
pre-built impression candidate lists. Metadata is deliberately not read.

Expected files in `data/Amazon/` are:

```
Electronics.train.csv
Electronics.valid.csv
Electronics.test.csv
```

Their required header is:

```
user_id,parent_asin,rating,timestamp,history
```

The timestamp is Unix time in milliseconds and history is a space-separated
sequence of earlier product IDs. The default run selects the first 5,000 valid
train users in file order, then retains every train, validation and test record
for those users. This keeps development practical and reproducible. Use
`--max-users 0` only when sufficient time and disk space are available for every
user.

```powershell
python -m bgs.amazon_preprocess
python -m bgs.amazon_baseline
python -m unittest discover -s tests -v
```

To select a different development size:

```powershell
python -m bgs.amazon_preprocess --max-users 10000 --force
python -m bgs.amazon_baseline --force
```

Preprocessing writes `outputs/amazon/processed/{train,valid,test}.jsonl`,
`statistics.json`, `issues.jsonl` and `manifest.json`. It streams the CSV data,
validates the actual header and data types, removes duplicate selected events,
reports malformed rows, checks history IDs against target products in the
selected records, and records timestamp ordering. It leaves repeated history
items unchanged because they may represent repeated purchases.

The baseline produces `rb_valid.csv`, `rb_test.csv`, and `report.json` under
`outputs/amazon/baseline/`. Each validation/test interaction is one positive
next product plus 99 distinct uniformly sampled negative products. The negative
sampler is fixed at seed 42 and excludes the target and products already in that
event's history. Candidates are ranked by mean item-item cosine similarity to
known history products; item vectors are binary sets of prior users who
interacted with the product. For every event, validation uses train target
interactions strictly before that event's timestamp; test uses train and
validation target interactions strictly before that test event's timestamp.
This handles global timestamp overlap across different users without using
future interactions. The actual next target is never used as a model feature.

Recall, MRR and NDCG are macro averages at 5 and 10. These are sampled
next-item metrics, so they are not directly comparable with MIND's
impression-ranking metrics. The test metrics are final-protocol results only;
model choices belong on validation data.

## Step 3: semantic representations

Step 3 is separate from both behavioural baselines. It uses the fixed pretrained
Sentence Transformer model `sentence-transformers/all-MiniLM-L6-v2` on CPU, with
normalized embeddings, a maximum sequence length of 256, and a 2,000-character
text cap (text beyond the model input window would be discarded). Its standard
mean-pooling inference is run through Transformers because this Windows machine
blocks the Sentence Transformers package's optional scikit-learn binary. Create
the project virtual environment and install the required runtime first:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then create or reuse semantic caches:

```powershell
.\.venv\Scripts\python.exe -m bgs.semantic_mind
.\.venv\Scripts\python.exe -m bgs.semantic_amazon
```

MIND item text is title plus abstract. Amazon product text is title, description,
features, categories, and `store` as the observed brand field. Amazon metadata is
streamed line by line and only records for products referenced by the selected
interaction subset are retained. The original metadata file is never modified.

`outputs/semantic/mind/` stores item embedding rows, ID-to-row mappings, dev
impression user vectors, a model cache and `report.json`. `outputs/semantic/amazon/`
stores the analogous product vectors plus validation/test event user vectors.
User vectors are L2-normalized means of embedding rows for the event's supplied
history IDs. The representation builder only reads `history`; it does not read a
candidate, click label, or target product ID. Existing rankings are not changed.

### Strict bounded Step 3 development run

The time-bounded Step 3 command uses only 20 MIND dev instances and 20 Amazon
validation instances. It requires the model to already exist in the local cache;
it never downloads a model. It limits each item text to 1,000 characters, uses a
batch size of 8, and stops encoding at a 15-minute internal deadline so it can
write a report before the 20-minute hard limit.

```powershell
.\.venv\Scripts\python.exe -m bgs.semantic_development
```

It writes separate files under `outputs/semantic_development/`, leaving all
preprocessing, baseline, and earlier semantic output folders untouched. The root
report records elapsed time and incomplete work. Amazon metadata is read one
JSONL line at a time and stops immediately once every required history product
has been found.

## Verified local run

The supplied data produced 156,965 train impressions, 73,152 dev impressions,
and 65,238 unique news IDs. No behavior rows were dropped or referenced news IDs
missing. Empty histories: 3,238 train and 2,214 dev. Duplicate history tokens
removed: 79,363 train and 32,780 dev.

The baseline exported 2,740,998 dev candidates. Actual macro averages:

| Metric | @5 | @10 |
| --- | ---: | ---: |
| Recall | 0.326350 | 0.514235 |
| MRR | 0.183180 | 0.210653 |
| NDCG | 0.210560 | 0.275509 |

Coverage is limited: 2,543,679 candidate occurrences (92.8%) have no training
history vector, and 24,159 impressions have only zero scores. Thus news-ID
tie-breaking substantially affects these results; this is a simple starting
baseline, not evidence of a strong recommender. There are 33,195 training items
and 915,011 distinct user-item edges. Latest training snapshot:
2019-11-14 23:59:13; earliest dev impression: 2019-11-15 00:00:01.
The JSON reports contain full-precision results and source provenance.
