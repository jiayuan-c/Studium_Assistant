import os, json, sys
import fitz
import re
from dotenv import load_dotenv
from openai import OpenAI
import statistics
import pathlib

load_dotenv()
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# Convention: data/raw_pdfs/{program}.pdf -> data/chunks/{program}_chunks.json
# Add a handbook: drop {program}.pdf into data/raw_pdfs/ and run `python -m src.chunk program`
program = sys.argv[1] if len(sys.argv) > 1 else "stat"
PDF = f"data/raw_pdfs/{program}.pdf"
OUT_PATH = f"data/chunks/{program}_1_chunks.json"
doc = fitz.open(PDF)
print(f"Program: {program} | pages: {doc.page_count}")

# =============================================================================
# PART 1 — Extract module outline from the front pages via LLM
# =============================================================================
# LLM just learns the front part of the PDF to extract the module structures.
# return manifest with module code and title
front_text = "\n".join(doc[i].get_text() for i in range(min(20,doc.page_count))) 

SCHEMA = '{"modules": [{"code": "...", "title": "..."}, {"code": "...", "title": "..."}, ...]}'
prompt = f"""
You are reading the contents of a university module handbook.
Extract the ordered list of MODULES only (skip entries like Overview, Abbreviations,
Appendix, Curricula).
For each module return its code (e.g. "P 1", "WP 12") and its full title.
Return a JSON object with this shape: {SCHEMA}.
The contents text: {front_text}"""

resp = client.chat.completions.create(
    model="deepseek-v4-pro",
    messages=[{"role": "user", "content": prompt}],
    stream=False,
    reasoning_effort="high",
    extra_body={"thinking": {"type": "enabled"}},
    temperature=0,
    response_format={"type": "json_object"},   # return a JSON object, not a string
)

# check the number of extracted modules and print some of them
# manifest is the list of modules extracted by the LLM, with code and title for each module.
manifest = json.loads(resp.choices[0].message.content)["modules"]
print("modules:", len(manifest))
for m in manifest[:3] + manifest[-3:]:
    print(m)


# =============================================================================
# PART 2 — Locate each module's start page in the PDF
# =============================================================================
# use code and title from manifest to locate the starting page of each module in the PDF, so that we can chunk each module separately.
def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()   # normalize whitespace and case for easier matching

TOC_LINE = re.compile(r"\.{2,}\s*\d+\s*$") # catalogue page: point + page number

starts = []          # save page_index of the start of each module
mi = 0               # manifest index 
for page_index in range(doc.page_count):
    if mi >= len(manifest):
        break
    lines = [l for l in doc[page_index].get_text().splitlines() if l.strip()] # remove blank lines
    lines = [l for l in lines if not TOC_LINE.search(l)]   # remove catalog page lines, which can interfere with matching

    top = norm(" ".join(lines[:6]))          # the top 6 lines of the page, normalized for matching
    code = norm(manifest[mi]["code"])         
    title_head = norm(" ".join(manifest[mi]["title"].split()))  
    if re.search(rf"\b{re.escape(code)}\b", top) and title_head in top:
        starts.append(page_index)
        mi += 1

print("located:", len(starts), "of", len(manifest))
for j in (0, 1, 2, len(starts) - 1):
    print(manifest[j]["code"], "-> page", starts[j] + 1)   # +1 for 1-based page numbering

# =============================================================================
# PART 3 — Chunking each module's text based on the located start pages
# =============================================================================
# the module page numbers should be reasonable, so we can use the gaps between located start pages to estimate the typical module length in pages, and chunk each module's text accordingly.
gaps = [starts[i+1] - starts[i] for i in range(len(starts)-1)]
typical = int(statistics.median(gaps)) # 中位数 # for predicting the pages of the last module

chunks = []
for j, page in enumerate(starts):
    end = starts[j+1] if j+1 < len(starts) else min(page + typical, doc.page_count)
    text = "\n".join(doc[p].get_text() for p in range(page, end))
    chunks.append({
        "code": manifest[j]["code"],
        "title": manifest[j]["title"],
        "page_start": page + 1,
        "page_end": end,
        "raw_text": text
    })

# =============================================================================
# PART 4 - Gate/ Verifier
# =============================================================================
failures, warnings = [], []

# hard: all LLM-claimed modules must be located in the text
if len(starts) != len(manifest):
    failures.append(f"located {len(starts)} != manifest {len(manifest)}")

# hard: start pages must be strictly increasing
if any(starts[i] >= starts[i + 1] for i in range(len(starts) - 1)):
    failures.append("starts not strictly increasing")

# hard: code must be unique
codes = [c["code"] for c in chunks]
if len(set(codes)) != len(codes):
    failures.append("duplicate codes")

# hard: no empty chunks
empties = [c["code"] for c in chunks if not c["raw_text"].strip()]
if empties:
    failures.append(f"empty chunks: {empties}")
    
# soft: abnormally long chunks → might have missed a module
span = lambda c: c["page_end"] - c["page_start"] + 1
long_ones = [(c["code"], span(c)) for c in chunks if span(c) > 2 * typical]
if long_ones:
    warnings.append(f"abnormally long (possible missed module): {long_ones}")

print(f"\nGATE: {len(chunks)} chunks, typical span = {typical} pages")
for w in warnings: print("   ⚠ ", w)
if failures:
    print("❌ FAIL:")
    for f in failures: print("   -", f)
else:
    print("✅ all hard checks passed")

# =============================================================================
# PART 5 - Output
# =============================================================================
out = pathlib.Path(OUT_PATH)
out.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
print("wrote", out, "—", len(chunks), "chunks")