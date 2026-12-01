"""Semantic Document Search - Part 3: FastAPI search + ingestion API (Qdrant backend)."""
import asyncio
import os
import uuid
from collections import Counter, defaultdict
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import PurePath
from typing import Literal, Optional

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from fastapi import Depends, FastAPI, File, HTTPException, Request, Security, UploadFile
from fastapi.security import APIKeyHeader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from qdrant_client import AsyncQdrantClient, models
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-d, same as earlier assignments
VECTOR_DIM = 384
COLLECTION = os.getenv("COLLECTION", "documents")
ALLOWED_EXT = {".pdf": "pdf", ".docx": "docx", ".txt": "txt"}

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


# --------------------------------------------------------------------------- #
# Startup: load the model + Qdrant client ONCE
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = SentenceTransformer(MODEL_NAME)
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    app.state.client = (
        AsyncQdrantClient(location=":memory:") if url == ":memory:" else AsyncQdrantClient(url=url)
    )
    client = app.state.client
    if not await client.collection_exists(COLLECTION):
        await client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=VECTOR_DIM, distance=models.Distance.COSINE),
        )
        for field in ("source", "doc_type"):
            await client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    yield
    await client.close()


app = FastAPI(title="Semantic Document Search API", lifespan=lifespan)


# --------------------------------------------------------------------------- #
# Auth + error helpers
# --------------------------------------------------------------------------- #
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(key: Optional[str] = Security(api_key_header)):
    if not key or key != os.getenv("API_KEY", "dev-secret-key"):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@contextmanager
def storage_guard():
    """Any vector-store failure becomes a clean 503."""
    try:
        yield
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Storage backend unavailable: {exc}")


# --------------------------------------------------------------------------- #
# Schemas
# --------------------------------------------------------------------------- #
class SearchParams(BaseModel):
    top_k: int = Field(5, ge=1, le=20)
    doc_type: Optional[Literal["pdf", "docx", "txt"]] = None
    source: Optional[str] = None
    min_score: Optional[float] = Field(None, ge=-1.0, le=1.0)


class SearchRequest(SearchParams):
    query: str = Field(..., min_length=1, max_length=1000)


class BatchSearchRequest(SearchParams):
    queries: list[str] = Field(..., min_length=1, max_length=20)


class Hit(BaseModel):
    source: str
    page: Optional[int] = None
    section: Optional[str] = None
    score: float
    text: str


class SearchResponse(BaseModel):
    results: list[Hit]


class BatchSearchResponse(BaseModel):
    results: list[list[Hit]]


# --------------------------------------------------------------------------- #
# Search helpers
# --------------------------------------------------------------------------- #
async def embed(app: FastAPI, texts: list[str]) -> list[list[float]]:
    # model.encode is CPU-bound -> run in a worker thread so the event loop stays free
    vecs = await asyncio.to_thread(app.state.model.encode, texts, normalize_embeddings=True)
    return vecs.tolist()


def build_filter(p: SearchParams) -> Optional[models.Filter]:
    must = []
    if p.doc_type:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchValue(value=p.doc_type)))
    if p.source:
        must.append(models.FieldCondition(key="source", match=models.MatchValue(value=p.source)))
    return models.Filter(must=must) if must else None


async def query_one(client: AsyncQdrantClient, vec: list[float], p: SearchParams) -> list[Hit]:
    res = await client.query_points(
        COLLECTION,
        query=vec,
        limit=p.top_k,
        query_filter=build_filter(p),
        score_threshold=p.min_score,
        with_payload=True,
    )
    return [
        Hit(
            source=pt.payload["source"],
            page=pt.payload.get("page"),
            section=pt.payload.get("section"),
            score=round(pt.score, 4),
            text=pt.payload["text"],
        )
        for pt in res.points
    ]


# --------------------------------------------------------------------------- #
# Task 1: health, search, list documents
# --------------------------------------------------------------------------- #
@app.get("/health")
async def health(request: Request):
    try:
        ok = await request.app.state.client.collection_exists(COLLECTION)
    except Exception:
        ok = False
    return {"status": "ok" if ok else "degraded", "model": MODEL_NAME, "vector_store": ok}


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(verify_api_key)])
async def search(req: SearchRequest, request: Request):
    vec = (await embed(request.app, [req.query]))[0]
    with storage_guard():
        hits = await query_one(request.app.state.client, vec, req)
    return SearchResponse(results=hits)


@app.post("/search/batch", response_model=BatchSearchResponse, dependencies=[Depends(verify_api_key)])
async def search_batch(req: BatchSearchRequest, request: Request):
    vecs = await embed(request.app, req.queries)  # one encode call for all queries
    with storage_guard():
        client = request.app.state.client
        results = await asyncio.gather(*(query_one(client, v, req) for v in vecs))
    return BatchSearchResponse(results=list(results))


@app.get("/documents", dependencies=[Depends(verify_api_key)])
async def list_documents(request: Request):
    docs: dict[str, dict] = defaultdict(lambda: {"chunks": 0})
    with storage_guard():
        client = request.app.state.client
        offset = None
        while True:
            points, offset = await client.scroll(
                COLLECTION, limit=500, offset=offset, with_payload=["source", "doc_type", "ingested_at"],
            )
            for pt in points:
                d = docs[pt.payload["source"]]
                d["chunks"] += 1
                d["doc_type"] = pt.payload.get("doc_type")
                d["ingested_at"] = pt.payload.get("ingested_at")
            if offset is None:
                break
    return {"documents": [{"source": s, **info} for s, info in sorted(docs.items())]}


# --------------------------------------------------------------------------- #
# Text extraction -> list of (page, section, text) segments
# --------------------------------------------------------------------------- #
def extract_pdf(data: bytes):
    doc = fitz.open(stream=data, filetype="pdf")
    pages, sizes = [], Counter()
    for page in doc:
        lines = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"]).strip()
                if text:
                    size = max(s["size"] for s in line["spans"])
                    sizes[round(size)] += len(text)
                    lines.append((text, size))
        pages.append(lines)
    body = sizes.most_common(1)[0][0] if sizes else 0

    segments, section = [], None
    for pno, lines in enumerate(pages, start=1):
        buf = []
        for text, size in lines:
            if body and size >= body * 1.15 and len(text) < 100:  # bigger font => heading
                if buf:
                    segments.append((pno, section, " ".join(buf)))
                    buf = []
                section = text
            else:
                buf.append(text)
        if buf:
            segments.append((pno, section, " ".join(buf)))
    return segments


def extract_docx(data: bytes):
    doc = DocxDocument(BytesIO(data))
    segments, section, buf = [], None, []
    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        if para.style.name.lower().startswith("heading"):
            if buf:
                segments.append((1, section, " ".join(buf)))
                buf = []
            section = text
        else:
            buf.append(text)
    if buf:
        segments.append((1, section, " ".join(buf)))
    return segments


def extract_txt(data: bytes):
    text = data.decode("utf-8", errors="ignore")
    return [(1, None, text)] if text.strip() else []


EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx, ".txt": extract_txt}


# --------------------------------------------------------------------------- #
# Task 2: upload + delete
# --------------------------------------------------------------------------- #
@app.post("/documents", status_code=201, dependencies=[Depends(verify_api_key)])
async def upload_document(request: Request, file: UploadFile = File(...)):
    source = PurePath(file.filename or "").name
    ext = PurePath(source).suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(415, f"Unsupported file type '{ext or 'none'}'. Allowed: PDF, DOCX, TXT")

    data = await file.read()
    if not data:
        raise HTTPException(400, "Uploaded file is empty")

    try:
        segments = await asyncio.to_thread(EXTRACTORS[ext], data)
    except Exception:
        raise HTTPException(400, "Could not parse file - it may be corrupt")

    chunks = []  # (page, section, text)
    for page, section, text in segments:
        for piece in splitter.split_text(text):
            if piece.strip():
                chunks.append((page, section, piece))
    if not chunks:
        raise HTTPException(400, "No extractable text found in file")

    vectors = await embed(request.app, [c[2] for c in chunks])
    now = datetime.now(timezone.utc).isoformat()
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}:{i}")),  # stable IDs -> re-upload = update
            vector=vec,
            payload={
                "source": source, "doc_type": ALLOWED_EXT[ext], "page": page, "section": section,
                "chunk_index": i, "text": text, "ingested_at": now,
            },
        )
        for i, ((page, section, text), vec) in enumerate(zip(chunks, vectors))
    ]

    with storage_guard():
        client = request.app.state.client
        await client.delete(  # replace any older version of this file
            COLLECTION,
            points_selector=models.FilterSelector(
                filter=models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
            ),
        )
        await client.upsert(COLLECTION, points=points)
    return {"source": source, "doc_type": ALLOWED_EXT[ext], "chunks_indexed": len(points)}


@app.delete("/documents/{source}", dependencies=[Depends(verify_api_key)])
async def delete_document(source: str, request: Request):
    flt = models.Filter(must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))])
    with storage_guard():
        client = request.app.state.client
        count = (await client.count(COLLECTION, count_filter=flt, exact=True)).count
        if count == 0:
            raise HTTPException(404, f"No document named '{source}'")
        await client.delete(COLLECTION, points_selector=models.FilterSelector(filter=flt))
    return {"source": source, "chunks_deleted": count}
