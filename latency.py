"""Measure latency of 20 searches against a running server and report p50 / p95."""
import time

import httpx
import numpy as np

URL = "http://localhost:8000/search"
HEADERS = {"X-API-Key": "dev-secret-key"}
QUERIES = [
    "annual leave days", "sick leave certificate", "how to request leave", "carry over unused leave",
    "password policy", "laptop encryption", "report phishing", "remote work rules",
    "expense reimbursement", "maternity leave", "notice period", "code of conduct",
    "working hours", "overtime pay", "health insurance", "performance review",
    "training budget", "travel policy", "data retention", "holiday calendar",
]

with httpx.Client(timeout=30) as client:
    client.post(URL, headers=HEADERS, json={"query": "warm up", "top_k": 5})  # warm-up, not counted
    times = []
    for q in QUERIES:
        t0 = time.perf_counter()
        r = client.post(URL, headers=HEADERS, json={"query": q, "top_k": 5})
        times.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()

print(f"searches: {len(times)}")
print(f"p50: {np.percentile(times, 50):.1f} ms")
print(f"p95: {np.percentile(times, 95):.1f} ms")
print(f"min/max: {min(times):.1f} / {max(times):.1f} ms")
