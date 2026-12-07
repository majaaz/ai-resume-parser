import json
from io import BytesIO

import app as main
import httpx
import pytest
from fastapi.testclient import TestClient
from groq import RateLimitError
from pypdf import PdfWriter

client = TestClient(main.app)
GOOD = json.dumps({"name": "Asha Rao", "skills": ["Python"], "experiences": [{"company": "Acme"}]})


def make_pdf(text="", pages=1):
    """Build a minimal PDF by hand so the tests need no PDF-writing dependency."""
    if not text:
        writer, out = PdfWriter(), BytesIO()
        for _ in range(pages):
            writer.add_blank_page(200, 200)
        writer.write(out)
        return out.getvalue()
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 200] /Contents 4 0 R"
        " /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n"
    start = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    pdf += "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    pdf += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF"
    return pdf.encode()


def upload(data):
    return client.post("/parse", files={"file": ("resume.pdf", data, "application/pdf")})


@pytest.fixture
def llm(monkeypatch):
    """Replace the LLM with queued replies and record what it was sent."""
    calls, replies = [], []

    def fake(system, user, **options):
        calls.append((system, user))
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(main, "ask_llm", fake)
    return calls, replies


def test_home_page():
    assert "Resume" in client.get("/").text


def test_parse_sends_pdf_text_and_returns_validated_resume(llm):
    calls, replies = llm
    replies.append(GOOD)
    response = upload(make_pdf("Asha Rao Python"))
    assert response.status_code == 200
    assert response.json()["experiences"][0]["company"] == "Acme"
    assert response.json()["education"] == []
    assert "Asha Rao Python" in calls[0][1]


def test_parse_retries_once_then_fails(llm):
    _, replies = llm
    replies.extend(['{"skills": "not a list"}', GOOD])
    assert upload(make_pdf("Asha")).status_code == 200
    replies.extend(["not json", "not json"])
    assert upload(make_pdf("Asha")).status_code == 502


@pytest.mark.parametrize(
    "data, status",
    [
        (b"not a pdf", 400),
        (make_pdf(), 422),
        (make_pdf(pages=main.MAX_PAGES + 1), 413),
        (b"x" * (main.MAX_PDF_BYTES + 1), 413),
    ],
)
def test_bad_uploads_never_reach_the_llm(llm, data, status):
    assert upload(data).status_code == status
    assert llm[0] == []


def test_chat_is_grounded_in_the_resume(llm):
    calls, replies = llm
    replies.append("Python.")
    response = client.post("/chat", json={"question": "Skills?", "resume": json.loads(GOOD)})
    assert response.json() == {"answer": "Python."}
    assert "Asha Rao" in calls[0][0] and calls[0][1] == "Skills?"


def test_chat_rejects_oversized_input(llm):
    assert client.post("/chat", json={"question": "x" * 501, "resume": {}}).status_code == 422
    big = {"name": "x" * (main.MAX_RESUME_CHARS * 2)}
    assert client.post("/chat", json={"question": "Hi", "resume": big}).status_code == 413
    assert llm[0] == []


def test_api_key_whitespace_is_trimmed(monkeypatch):
    keys = []

    class FakeGroq:
        def __init__(self, api_key, **_):
            keys.append(api_key)
            raise main.GroqError("stop before the network call")

    monkeypatch.setenv("GROQ_API_KEY", " gsk_fake\n")
    monkeypatch.setattr(main, "Groq", FakeGroq)
    assert client.post("/chat", json={"question": "Hi", "resume": {}}).status_code == 502
    assert keys == ["gsk_fake"]


def test_rate_limit_is_reported(llm):
    response = httpx.Response(429, request=httpx.Request("POST", "https://example.test"))
    llm[1].append(RateLimitError("slow down", response=response, body=None))
    assert client.post("/chat", json={"question": "Hi", "resume": {}}).status_code == 429
