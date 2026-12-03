"""Convert WikiLingua records into the Gemini SFT schema and stage them in GCS."""
import argparse
import json
from pathlib import Path

SOURCE = 'gs://github-repo/generative-ai/gemini/tuning/summarization/wikilingua'


def convert(record):
    if 'contents' in record:
        contents = record['contents']
    else:
        roles = {'user': 'user', 'assistant': 'model', 'model': 'model'}
        contents = [{'role': roles[m['role']], 'parts': [{'text': m['content']}]}
                    for m in record['messages']]
    if [m['role'] for m in contents] != ['user', 'model']:
        raise ValueError('Expected one user and one model turn')
    if any(not p.get('text', '').strip() for m in contents for p in m['parts']):
        raise ValueError('Empty text part')
    return {'contents': contents}


def transform(source, destination, limit=None):
    count = 0
    with open(source, encoding='utf-8') as src, open(destination, 'w', encoding='utf-8') as dst:
        for line in src:
            if not line.strip():
                continue
            if limit is not None and count >= limit:
                break
            dst.write(json.dumps(convert(json.loads(line)), ensure_ascii=False) + '\n')
            count += 1
    if not count:
        raise ValueError('No examples found')
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bucket', required=True, help='Existing writable GCS bucket name, without gs://')
    parser.add_argument('--train-limit', type=int, default=None)
    parser.add_argument('--val-limit', type=int, default=None)
    args = parser.parse_args()
    from google.cloud import storage
    client = storage.Client()
    source_bucket = client.bucket('github-repo')
    target_bucket = client.bucket(args.bucket)
    raw = Path('data/raw'); raw.mkdir(parents=True, exist_ok=True)
    prepared = Path('data/prepared'); prepared.mkdir(parents=True, exist_ok=True)
    prefix = SOURCE.removeprefix('gs://github-repo/')
    for filename in ['sft_train_samples.jsonl', 'sft_val_samples.jsonl', 'sft_test_samples.csv']:
        source_bucket.blob(f'{prefix}/{filename}').download_to_filename(str(raw / filename))
    for split, filename, limit in [('train', 'sft_train_samples.jsonl', args.train_limit), ('val', 'sft_val_samples.jsonl', args.val_limit)]:
        out = prepared / filename
        n = transform(raw / filename, out, limit)
        target_bucket.blob(f'{split}/{filename}').upload_from_filename(str(out), content_type='application/jsonl')
        print(f'{n} examples -> gs://{args.bucket}/{split}/{filename}')
    print('Held-out test data remains in data/raw/sft_test_samples.csv')

if __name__ == '__main__':
    main()
