import os, json, time, requests
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
QDRANT_URL = os.environ["QDRANT_URL"].rstrip("/")
QDRANT_KEY = os.environ["QDRANT_API_KEY"]
GEMINI_KEY = os.environ["GEMINI_API_KEY"]

MODEL = "gemini-embedding-001"
COLLECTION = "modules_stats"
QH = {"api-key": QDRANT_KEY}
PROGRAMS = ["stat", "eco", "lps"]   # handbooks to index (add more here)


def embed(text):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:embedContent"
    for _ in range(8):
        r = requests.post(url, params={"key": GEMINI_KEY},
                          json={"content": {"parts": [{"text": text}]}})
        if r.status_code == 429:          # free-tier rate limit -> wait and retry
            print("  rate limited, waiting 30s...")
            time.sleep(30)
            continue
        r.raise_for_status()
        return r.json()["embedding"]["values"]
    raise RuntimeError("still rate limited after retries")


def main():
    points, pid = [], 0
    for program in PROGRAMS:
        chunks = json.loads(Path(f"data/chunks/{program}_chunks.json").read_text())
        modules = {m["code"]: m for m in
                   json.loads(Path(f"data/processed/{program}_modules.json").read_text())}
        for ch in chunks:
            m = modules.get(ch["code"], {})
            points.append({
                "id": pid,
                "vector": embed(ch["raw_text"]),
                "payload": {
                    "content": ch["raw_text"],
                    "metadata": {"program": program, "code": ch["code"],
                                 "name": m.get("name"), "ects": m.get("ects"),
                                 "kind": m.get("kind")},
                },
            })
            print(f"[{program}] {ch['code']} {m.get('name', '')}")
            pid += 1

    dim = len(points[0]["vector"])
    requests.delete(f"{QDRANT_URL}/collections/{COLLECTION}", headers=QH)
    requests.put(f"{QDRANT_URL}/collections/{COLLECTION}", headers=QH,
                 json={"vectors": {"size": dim, "distance": "Cosine"}})
    requests.put(f"{QDRANT_URL}/collections/{COLLECTION}/points?wait=true",
                 headers=QH, json={"points": points})
    print(f"Done: {len(points)} modules ({', '.join(PROGRAMS)}) in Qdrant '{COLLECTION}', dim={dim}")


if __name__ == "__main__":
    main()
