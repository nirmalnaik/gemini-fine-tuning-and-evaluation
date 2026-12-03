"""Submit an explicitly requested supervised tuning job; save the job identifier."""
import argparse
import json
from pathlib import Path


def client():
    from google import genai
    from google.genai import types
    return genai.Client(http_options=types.HttpOptions(api_version='v1beta1'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    submit = commands.add_parser('submit')
    submit.add_argument('--bucket', required=True)
    submit.add_argument('--model', default='gemini-3.5-flash-lite')
    status = commands.add_parser('status')
    status.add_argument('--job', required=True)
    args = p.parse_args()
    from google.genai import types
    api = client()
    if args.command == 'submit':
        job = api.tunings.tune(
            base_model=args.model,
            training_dataset=types.TuningDataset(gcs_uri=f'gs://{args.bucket}/train/sft_train_samples.jsonl'),
            config=types.CreateTuningJobConfig(
                tuned_model_display_name='wikilingua-summarizer',
                validation_dataset=types.TuningValidationDataset(gcs_uri=f'gs://{args.bucket}/val/sft_val_samples.jsonl'),
            ),
        )
    else:
        job = api.tunings.get(name=args.job)
    output = {'job': job.name, 'state': str(job.state)}
    if job.tuned_model:
        output['endpoint'] = job.tuned_model.endpoint
        output['model'] = job.tuned_model.model
    Path('results').mkdir(exist_ok=True)
    Path('results/tuning_job.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))

if __name__ == '__main__':
    main()
