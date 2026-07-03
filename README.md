# RAG Studium Assistant

This project contains a structured extraction of the RWTH MSInf module handbook for
RAG ingestion.

## Generated Data

Run:

```powershell
python scripts\chunk_module_handbook.py --pdf ..\RWTH_MSInf_2023_en_SoSe2026.pdf --out-dir data\processed
```

Outputs:

- `data/processed/module_handbook.sqlite` - relational database for querying modules and chunks.
- `data/processed/modules.jsonl` - one structured JSON record per module occurrence.
- `data/processed/chunks.jsonl` - retrieval-ready chunks with stable ids and metadata.
- `data/processed/ingestion_summary.json` - source and count summary.

## SQLite Shape

- `documents`: source PDF metadata.
- `modules`: one row per module occurrence, including page range, credits, language,
  coordinator, prerequisites, content, learning outcomes, exams, offer nodes, raw text,
  and the full extracted field JSON.
- `chunks`: RAG chunks keyed by `chunk_id`, linked to `record_id` and `module_id`.

`record_id` is the primary key for a module occurrence. `module_id` remains the RWTH
identifier; it is not unique because the handbook can list the same module in more
than one catalog area.
