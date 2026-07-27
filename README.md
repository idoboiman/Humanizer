# Humanizer

Fully automatic local pipeline:

1. Split input into sentences
2. Generate many T5 paraphrases per flagged sentence
3. Score the document with a **local detector** (Desklib)
4. Re-paraphrase high-risk spans until the AI-score is at/under the target (or max rounds)

## Models

| Role | Model | Notes |
| --- | --- | --- |
| Paraphraser | [`humarin/chatgpt_paraphraser_on_T5_base`](https://huggingface.co/humarin/chatgpt_paraphraser_on_T5_base) | ~220M |
| Detector | [`desklib/ai-text-detector-v1.01`](https://huggingface.co/desklib/ai-text-detector-v1.01) | DeBERTa-v3-large, RAID leaderboard |

## Run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000

First launch downloads Desklib + T5 (a few GB into the Hugging Face cache).

## API

`POST /api/humanize`

```json
{
  "text": "Your paragraph here.",
  "num_options": 8,
  "target_ai_score": 0.15,
  "max_rounds": 50,
  "no_em_dashes": true,
  "seed": null
}
```

**Note:** Passing this local detector does not guarantee passing commercial detectors. The loop optimizes against the scorer you run locally.
