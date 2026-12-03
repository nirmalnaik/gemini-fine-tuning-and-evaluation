"""Compare baseline and tuned model on identical held-out article prompts."""
import argparse
import csv
import json
from pathlib import Path


def score_pair(reference, prediction, scorer):
    return {k: v.fmeasure for k, v in scorer.score(reference, prediction).items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test', default='data/raw/sft_test_samples.csv')
    p.add_argument('--base-model', default='gemini-3.5-flash-lite')
    p.add_argument('--endpoint', help='Tuned model endpoint; omit for baseline-only evaluation')
    p.add_argument('--limit', type=int, default=20)
    args = p.parse_args()
    if args.limit < 1:
        p.error('--limit must be positive')
    from google.genai import types
    from rouge_score import rouge_scorer
    from src.tune import client
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    api = client()
    config = types.GenerateContentConfig(temperature=0.1)
    with open(args.test, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))[:args.limit]
    if not rows or not {'input_text', 'output_text'} <= rows[0].keys():
        raise ValueError('Test CSV requires input_text and output_text columns')
    models = {'base': args.base_model}
    if args.endpoint:
        models['tuned'] = args.endpoint
    records = []
    for i, row in enumerate(rows):
        for label, model in models.items():
            record = {'id': i, 'model': label, 'reference': row['output_text']}
            try:
                response = api.models.generate_content(model=model, contents=row['input_text'], config=config)
                prediction = response.text
                if not prediction or not prediction.strip():
                    raise ValueError('Empty prediction')
                record.update(prediction=prediction, **score_pair(row['output_text'], prediction, scorer))
            except Exception as exc:
                record['error'] = type(exc).__name__
            records.append(record)
    # Compare only examples successful for every requested model.
    complete_ids = {i for i in range(len(rows)) if all(any(r['id'] == i and r['model'] == m and 'error' not in r for r in records) for m in models)}
    metrics = ['rouge1', 'rouge2', 'rougeL']
    summary = {'requested_examples': len(rows), 'paired_successes': len(complete_ids), 'scores': {}}
    for label in models:
        valid = [r for r in records if r['model'] == label and r['id'] in complete_ids]
        summary['scores'][label] = {k: sum(r[k] for r in valid) / len(valid) if valid else None for k in metrics}
    summary['failed_calls'] = sum('error' in r for r in records)
    dest = Path('results'); dest.mkdir(exist_ok=True)
    name = 'comparison' if args.endpoint else 'baseline'
    (dest / f'{name}_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (dest / f'{name}_predictions.json').write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
