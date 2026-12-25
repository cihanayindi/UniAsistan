# UniAsistan

A question-answering assistant for university documents, built with Retrieval-Augmented Generation (RAG). Users ask questions in Turkish and get answers based on regulations, directives and guides, together with links to the sources.

> **Unofficial project.** UniAsistan is a student graduation project. It is not affiliated with, endorsed by or operated by Aydın Adnan Menderes University (ADÜ). Answers may be wrong or outdated; always check the official source.

[Türkçe özet](#türkçe-özet)

## Features

- Streaming answers with source links
- Hybrid retrieval: FAISS semantic search and BM25, merged with Reciprocal Rank Fusion
- Filtering by faculty or unit
- Accounts, conversation history, search and pinning
- Answer feedback and regeneration
- Weekly cafeteria menu, read live from the university website
- Optional sentence-to-source grounding

## Architecture

| Part | Technology | Location |
|---|---|---|
| Frontend | Next.js (App Router), TypeScript, Tailwind CSS | `frontend/uniasistan-frontend/` |
| API | FastAPI, SQLAlchemy, Alembic, PostgreSQL | `backend/app/` |
| RAG runtime | FAISS, BM25, `intfloat/multilingual-e5-large`, Gemini | `backend/rag/` |
| Offline pipeline | Text extraction, chunking, embedding | `rag/pipeline/` |
| Evaluation | Retrieval, answer quality and latency scripts | `rag/evaluation/` |

```
question → query expansion → FAISS + BM25 → RRF merge → prompt → Gemini → answer + sources
```

## What is not included

The source documents, the generated index and the evaluation question set are **not** in this repository, because the documents belong to the university. Without an index the application still starts, and accounts and conversations work, but it cannot answer document questions, and the Sources page has no data.

To use your own documents, see `rag/pipeline/extract.py` for the expected `rag/data/` layout, then run:

```bash
pip install -r rag/requirements.txt
python rag/pipeline/run_pipeline.py
```

The index is written to `rag/output/`.

## Getting started

### Docker

```bash
cp .env.example .env
cp backend/.env.production.example backend/.env.production
# Fill in both files, then:
docker compose up -d --build
docker compose exec backend alembic upgrade head
```

Open <http://localhost>. For Vertex AI, HTTPS and other notes, see [docs/setup.md](docs/setup.md) (Turkish).

### Local development

You need Python 3.12, Node.js 20.9 or newer, and PostgreSQL with an empty `uniasistan` database.

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env            # then fill it in
alembic upgrade head
uvicorn app.main:app --reload
```

```bash
cd frontend/uniasistan-frontend
npm install
npm run dev
```

The app runs at <http://localhost:3000> and the API docs at <http://localhost:8000/docs>.

## Known limitations

- Registration is open, and there is no rate limiting on login, registration or chat. Add limits before exposing an instance to the internet, since every question can create LLM costs.
- Questions and answers are stored in the database and written to `backend/logs/`.
- The cafeteria menu depends on the page structure of the university website.

## License

The code is released under the [MIT License](LICENSE). The offline pipeline uses [PyMuPDF](https://pymupdf.readthedocs.io/), which is licensed separately under AGPL-3.0 or a commercial license. Its terms apply if you distribute or host software that includes it.

## Türkçe özet

UniAsistan, üniversite belgelerine dayanarak Türkçe soruları kaynak göstererek yanıtlayan bir yapay zeka asistanıdır. Bitirme projesi olarak geliştirilmiştir ve **Aydın Adnan Menderes Üniversitesi'nin resmi bir hizmeti değildir**.

Üniversite belgeleri ve bunlardan üretilen index bu depoda yer almaz. Kurulum için yukarıdaki adımları, sunucu kurulumu için [docs/setup.md](docs/setup.md) dosyasını izleyebilirsin.
