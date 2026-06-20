import requests
from . import planner
from fastapi import FastAPI
from pydantic import BaseModel
import os, json
from dotenv import load_dotenv
from openai import OpenAI

app = FastAPI(title="Study Planner API")
load_dotenv()
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# ---------- Deterministic tools (wrap planner directly, no external API) ----------

class BuildReq(BaseModel):
    track: str
    preferred: list[str] | None = None
    start: str = "WiSe"    #default
    num_semesters: int = 4 #default

class ValidateReq(BaseModel):
    plan: list[str]
    track: str

@app.get("/get_program_requirements")
def get_program_requirements():
    return planner.rules

@app.post("/build_plan")
def build_plan(req: BuildReq):
    return planner.build_plan(req.track, req.preferred, req.start, req.num_semesters)

@app.post("/validate_plan")
def validate_plan(req: ValidateReq):
    return planner.validate_plan(req.plan, req.track)

@app.get("/query_modules")
def query_modules(kind: str | None = None, q: str | None = None, code: str| None = None):
    out = []
    for mcode, m in planner.modules.items():
        if kind and m.get("kind") != kind:
            continue
        if q and q.lower() not in m.get("name", "").lower():
            continue
        if code and code.strip().lower() != mcode.strip().lower():
            continue
        out.append({"code": mcode, "name": m["name"], "ects": m["ects"],
                    "kind": m["kind"], "rota": m.get("rota")})
    return out

# ---------- Retrieval tools (placeholder for now, wire up the API next) ----------

class SearchReq(BaseModel):
    query: str
    k: int = 8

@app.post("/semantic_search")
def semantic_search(req: SearchReq):
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    qdrant_url = os.environ["QDRANT_URL"].rstrip("/")
    qdrant_key = os.environ["QDRANT_API_KEY"]

    # 1) embed the query with the SAME model used to build the index
    emb = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
        params={"key": gemini_key},
        json={"content": {"parts": [{"text": req.query}]}},
    ).json()["embedding"]["values"]

    # 2) vector search in Qdrant, then keep only electives (top-k)
    res = requests.post(
        f"{qdrant_url}/collections/modules_stats/points/query",
        headers={"api-key": qdrant_key},
        json={"query": emb, "limit": 30, "with_payload": True},
    ).json()
    codes = [p["payload"]["metadata"]["code"] for p in res["result"]["points"]]
    electives = [c for c in codes
                 if planner.modules.get(c, {}).get("kind") == "elective"][:req.k]
    return {"query": req.query, "results": electives}