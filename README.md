# Semantic Document Search - Part 3 (FastAPI)

## Run
```bash
pip install -r requirements.txt
docker run -d -p 6333:6333 qdrant/qdrant        # vector store
set API_KEY=my-secret                            # Windows (use export on Linux/Mac)
uvicorn app.main:app --reload
```
Docs: http://localhost:8000/docs  (click Authorize -> X-API-Key)

## Test & latency
```bash
pytest -v                # uses in-memory Qdrant, no Docker needed
python latency.py        # server must be running, with documents indexed (edit API key if changed)
```

## Submission table
| Endpoint | Status codes | Tested (Y/N) |
|---|---|---|
| GET /health | 200 | Y |
| POST /search | 200, 401, 422, 503 | Y |
| POST /search/batch (bonus) | 200, 401, 422, 503 | N (add a test if you want) |
| GET /documents | 200, 401, 503 | Y |
| POST /documents | 201, 400, 401, 415, 503 | Y |
| DELETE /documents/{source} | 200, 401, 404, 503 | Y |

Latency (20 searches): p50 = ___ ms, p95 = ___ ms   <- paste the output of latency.py
