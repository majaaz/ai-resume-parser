# AI Resume Parser

Upload a PDF resume, get structured JSON, and ask questions that are answered only from that resume.

**Live demo:** https://ai-resume-parser-iota.vercel.app

Built with Python, FastAPI, Pydantic, pypdf and the Groq API (`openai/gpt-oss-120b`).

## How it works

1. `POST /parse` extracts the PDF text and asks the LLM for JSON that matches a Pydantic schema. The result is validated, with one retry if it does not fit.
2. `POST /chat` takes a question and the parsed resume. The prompt tells the LLM to use only that data and to say so when the answer is not there.

The browser holds the parsed resume and sends it with each question, so a PDF is parsed once and the app needs no database.

## Run it locally

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
uvicorn app:app --reload
```

Add your [Groq API key](https://console.groq.com/keys) to `.env`, then open http://127.0.0.1:8000. API docs are at `/docs`.

Run the tests with `pytest`. They use a fake LLM, so they need no API key.

## Deploy to Vercel

Import this repository in Vercel and add `GROQ_API_KEY` as an environment variable. No other setup is needed.

## Limits

- PDFs up to 4 MB and 10 pages. Scanned PDFs are not supported because there is no OCR.
- There is no login or per-user rate limit, so all visitors share one Groq quota.
