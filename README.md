# Gemini Fine-Tuning & Evaluation

## Project Overview
A supervised fine-tuning workflow for article summarization using Gemini and the WikiLingua dataset. The project prepares training data, submits a managed tuning job on Google Cloud, and compares the base and tuned models using ROUGE metrics on a held-out test set.

**Tech stack:** Python · Google Gen AI SDK · Google Cloud Storage · Gemini · ROUGE

## Architecture

[![Gemini fine-tuning architecture](docs/portfolio/architecture.svg)](docs/portfolio/architecture.svg)

- **Data preparation:** Convert article-summary pairs into Gemini-compatible JSONL and upload training and validation data to Cloud Storage.
- **Model tuning:** Submit a supervised fine-tuning job for Gemini 3.5 Flash-Lite and retrieve the tuned model endpoint.
- **Evaluation:** Run identical test inputs through both models and calculate ROUGE-1, ROUGE-2 and ROUGE-L F1 scores against reference summaries.
- **Reporting:** Export predictions, failure counts and aggregate scores. Paired comparisons use only examples successfully processed by both models.

## Project Structure

```text
├── docs/portfolio/       # Portfolio architecture SVG
├── notebooks/            # Interactive workshop walkthrough
├── src/
│   ├── prepare.py        # Dataset conversion and upload
│   ├── tune.py           # Submit and monitor tuning jobs
│   └── evaluate.py       # Inference and ROUGE evaluation
├── tests/                # Dataset preparation tests
└── requirements.txt
```

## Setup and Usage

Prerequisites: Python 3.10+, authenticated Google Cloud CLI, a billing-enabled project with Gemini tuning and inference access, and a writable Cloud Storage bucket. Cloud operations may incur charges.

```bash
python -m pip install -r requirements.txt
gcloud auth application-default login
```

Set your Google Cloud configuration (PowerShell users can use `$env:VARIABLE = "value"` instead):

```bash
export GOOGLE_CLOUD_PROJECT=your-project-id
export GOOGLE_CLOUD_LOCATION=us
export GOOGLE_GENAI_USE_ENTERPRISE=True
```

Use a supported location and model for your project. Run the workflow:

```bash
python -m src.prepare --bucket your-bucket
python -m src.evaluate --limit 20
python -m src.tune submit --bucket your-bucket
python -m src.tune status --job YOUR_JOB_RESOURCE_NAME
# Once the tuning job succeeds:
python -m src.evaluate --endpoint YOUR_TUNED_ENDPOINT --limit 20
```

Run the local dataset preparation tests:

```bash
python -m unittest discover -s tests -v
```

## Evaluation

ROUGE measures overlap with reference summaries; it does not independently establish factual accuracy. The repository includes the evaluation code but no claimed cloud benchmark results.

## Acknowledgements

Reconstructed from the GDG Cloud Toronto hands-on workshop (November 28, 2026), with Ram and Dev Shah at TribalScale. The original temporary lab environment was not recovered. Local data preparation tests pass; managed training and cloud evaluation have not been rerun for this repository.

- [Google Cloud workshop lab](https://www.skills.google/focuses/104686?parent=catalog)
- [Google Cloud example notebook](https://github.com/GoogleCloudPlatform/generative-ai/blob/main/gemini/tuning/sft_gemini_summarization.ipynb)
- [WikiLingua dataset](https://github.com/esdurmus/Wikilingua)
