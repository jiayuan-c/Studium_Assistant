import os, json, sys, pathlib
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# Convention: data/chunks/{program}_chunks.json -> data/processed/{program}_modules.json
# run file by 'python src/extract.py program'
program = sys.argv[1] if len(sys.argv) > 1 else "stat"
chunks = json.loads(pathlib.Path(f"data/chunks/{program}_chunks.json").read_text(encoding='utf-8'))
OUT_PATH = f"data/processed/{program}_0_modules.json"
print(f"Program: {program} | {len(chunks)} chunks")

SCHEMA_PROMPT = """
You extract structured data from ONE module of a university module handbook. 
Use ONLY the provided text. Return a JSON object with these keys:

- "ects": integer — the module's TOTAL credits. AUTHORITATIVE source is the prose
  sentence like "...N ECTS credits have to be acquired" (NOT the component table).
- "rota": list of semesters offered, each exactly "WiSe" or "SoSe".
- "recommended_semester": integer or null (from "Recommended semester: N").
- "duration_semesters": integer (from "...takes N semester(s)"; default 1).
- "scheduling_notes": string or null — free-text advice on WHEN to take it
  (interwoven courses, "can be attended later", etc.). null if none.
- "language": string (from "Language(s)", e.g. "English").
- "evidence": {
    "ects_prose": the exact sentence you took the ECTS from,
    "workload_hours": integer or null (total hours, e.g. "...about N hours..."),
    "component_ects": list of the per-component ECTS numbers from the table
  }
Return ONLY the JSON object."""

def extract(chunk):
    resp = client.chat.completions.create(
        model="deepseek-v4-pro",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SCHEMA_PROMPT},
            {"role": "user", "content": chunk["raw_text"]},
        ],
    )
    return json.loads(resp.choices[0].message.content) # convert json to python dict

def kind_of(code):
    return "elective" if code.strip().upper().startswith("WP") else "mandatory"

# raw_text is not included in modules.json — it stays in chunks.json for Flow B (RAG)
def build_record(chunk):
    f = extract(chunk)
    return {
        "code": chunk["code"],
        "name": chunk["title"],
        "kind": kind_of(chunk["code"]),
        "ects": f.get("ects"),
        "rota": f.get("rota"),
        "recommended_semester": f.get("recommended_semester"),
        "duration_semesters": f.get("duration_semesters"),
        "scheduling_notes": f.get("scheduling_notes"),
        "language": f.get("language"),
        "evidence": f.get("evidence", {}),
        "page_start": chunk["page_start"],
        "page_end": chunk["page_end"],
    } 


# ---------------- EXTRACT FROM EACH CHUNK----------------
modules = []
for i, ch in enumerate(chunks, 1):
    print(f"[{i}/{len(chunks)}] {ch['code']}")
    modules.append(build_record(ch))

# ---------------- GATE ----------------
failures, warnings = [], []

for m in modules:
    t, ects = m["code"], m["ects"]
    ev = m.get("evidence") or {}
    hours, comp = ev.get("workload_hours"), (ev.get("component_ects") or [])

    # hard: ects must be positive int
    if not isinstance(ects, int) or ects <= 0:
        failures.append(f"{t}: bad/missing ects ({ects})"); continue
    
    # hard: ects must be in the original prose
    if str(ects) not in (ev.get("ects_prose") or ""):         
        failures.append(f"{t}: ects {ects} not in ects_prose")

    # hard: if hours given, must be consistent with ects (30h/ ECT)
    if hours:                                                  
        if round(hours / 30) != ects:
            failures.append(f"{t}: hours/30={hours/30:.1f} != ects {ects}")
    else:
        warnings.append(f"{t}: no workload_hours (weaker check)")

    # soft: if component_ects given, must sum to total ects
    if comp and sum(comp) != ects:                           
        warnings.append(f"{t}: components {sum(comp)} != ects {ects}")
    if not m["rota"] or any(r not in ("WiSe", "SoSe") for r in m["rota"]):
        failures.append(f"{t}: bad rota {m['rota']}")

# hard: module count and mandatory ECTS sum checks
if len(modules) != len(chunks):
    failures.append(f"module count {len(modules)} != {len(chunks)}")
print(f"\n0c GATE: {len(modules)} modules")
for w in warnings: print("   ⚠ ", w)
if failures:
    print("❌ FAIL:")
    for f in failures: print("   -", f)
else:
    pathlib.Path(OUT_PATH).write_text(
        json.dumps(modules, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✅ all hard checks passed → wrote {OUT_PATH}")