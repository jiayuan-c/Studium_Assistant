import requests
from . import planner
from fastapi import FastAPI
from pydantic import BaseModel
import os
from dotenv import load_dotenv

app = FastAPI(title="Study Planner API")
load_dotenv()


# Validate/normalize the LLM-supplied program & track so a wrong value returns a
# helpful hint (the agent can self-correct) instead of crashing with a 500.
def resolve_program(program):
    p = (program or "").strip().lower()
    if p not in planner.DATA:
        return None, {"error": f"unknown program '{program}'. Use exactly one of: {list(planner.DATA)}"}
    return p, None

def bad_track(program, track):
    tracks = planner.DATA[program]["rules"]["tracks"]
    if track not in tracks:
        return {"error": f"unknown track '{track}' for program '{program}'. Use one of: {list(tracks)}"}
    return None


# ---------- Deterministic tools (wrap the planner; one handbook per `program`) ----------

class BuildReq(BaseModel):
    program: str
    track: str
    preferred: list[str] | None = None
    start: str = "WiSe"               # default
    num_semesters: int = 4            # default
    max_ects_per_sem: int | None = None   # optional soft cap; student can lower it on feedback

class ValidateReq(BaseModel):
    program: str
    plan: list[str]
    track: str

@app.get("/get_program_requirements")
def get_program_requirements(program: str):
    program, err = resolve_program(program)
    return err or planner.DATA[program]["rules"]

@app.post("/build_plan")
def build_plan(req: BuildReq):
    program, err = resolve_program(req.program)
    if err:
        return err
    if (terr := bad_track(program, req.track)):
        return terr
    return planner.build_plan(program, req.track, req.preferred, req.start,
                              req.num_semesters, req.max_ects_per_sem)

@app.post("/validate_plan")
def validate_plan(req: ValidateReq):
    program, err = resolve_program(req.program)
    if err:
        return err
    if (terr := bad_track(program, req.track)):
        return terr
    return planner.validate_plan(program, req.plan, req.track)

@app.get("/query_modules")
def query_modules(program: str, kind: str | None = None, q: str | None = None, code: str | None = None):
    program, err = resolve_program(program)
    if err:
        return err
    out = []
    for mcode, m in planner.DATA[program]["modules"].items():
        if kind and m.get("kind") != kind:
            continue
        if q and q.lower() not in m.get("name", "").lower():
            continue
        if code and code.strip().lower() != mcode.strip().lower():
            continue
        out.append({"code": mcode, "name": m["name"], "ects": m["ects"],
                    "kind": m["kind"], "rota": m.get("rota")})
    return out

# ---------- Retrieval tool (real Qdrant vector search, scoped to a program) ----------

class SearchReq(BaseModel):
    program: str
    query: str
    k: int = 8

@app.post("/semantic_search")
def semantic_search(req: SearchReq):
    program, err = resolve_program(req.program)
    if err:
        return err
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    qdrant_url = os.environ["QDRANT_URL"].rstrip("/")
    qdrant_key = os.environ["QDRANT_API_KEY"]

    # 1) embed the query with the SAME model used to build the index
    emb = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:embedContent",
        params={"key": gemini_key},
        json={"content": {"parts": [{"text": req.query}]}},
    ).json()["embedding"]["values"]

    # 2) vector search in Qdrant, keep only THIS program's electives (top-k)
    res = requests.post(
        f"{qdrant_url}/collections/modules_stats/points/query",
        headers={"api-key": qdrant_key},
        json={"query": emb, "limit": 50, "with_payload": True},
    ).json()
    results = []
    for p in res["result"]["points"]:
        md = p["payload"]["metadata"]
        if md.get("program") == program and md.get("kind") == "elective":
            results.append(md["code"])
            if len(results) >= req.k:
                break
    return {"query": req.query, "results": results}
