"""Stand-in HalluciSense server for local demos/CI (NOT a real scorer: returns a fixed score).

  uvicorn scripts.mock_hallucisense:app --port 9000
  export HALLUCISENSE_URL=http://localhost:9000
"""
from fastapi import FastAPI

app = FastAPI(title="mock-hallucisense")


@app.post("/api/score")
def score(body: dict) -> dict:
    return {"h_score": 0.5, "note": "mock"}
