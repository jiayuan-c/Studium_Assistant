#!/usr/bin/env python
"""Extract RWTH module handbook entries as module-level RAG chunks."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import fitz


TOC_ENTRY_RE = re.compile(r"^\[(?P<id>\d{7})\]\s+(?P<title>.+?)\.{3,}\s*(?P<page>\d+)\s*>?$")
PAGE_FOOTER_RE = re.compile(r"^Page \d+ of \d+$")
MODULE_HEADER_RE = re.compile(r"^(?P<title>.+?)\s+\((?P<id>\d{7})\)$")

FIELD_LABELS = {
    "Module titel": "module_title",
    "Identifier": "module_id",
    "Version": "version",
    "Duration (Semester)": "duration_semester",
    "Cycle (Semester)": "cycle_semester",
    "Valid from": "valid_from",
    "Valid until": "valid_until",
    "Module level": "module_level",
    "Content": "content",
    "Learning Objectives/\nLearning Outcomes": "learning_outcomes",
    "Teaching and Learning\nMethods": "teaching_learning_methods",
    "(Study-Specific)\nPrerequisites": "study_specific_prerequisites",
    "(recommended)\nRequirements": "recommended_requirements",
    "References": "references",
    "Language": "language",
    "Examination Terms": "examination_terms",
    "Miscellaneous": "miscellaneous",
    "Module coordinator": "module_coordinator",
    "ECTS Credits": "ects_credits",
    "Contact time (WSH)": "contact_time_wsh",
    "Examination duration\n(min)": "examination_duration_min",
    "Total hours (h)": "total_hours_h",
    "Contact hours (h)": "contact_hours_h",
    "Self-study hours (h)": "self_study_hours_h",
    "Exam node": "exam_node",
    "Offer node": "offer_node",
}


@dataclass
class ModuleRecord:
    record_id: str
    module_id: str
    title: str
    module_type: str
    catalog_area: str
    page_start: int
    page_end: int
    source_pdf: str
    fields: dict[str, str]
    field_lines: dict[str, list[str]]
    raw_text: str


@dataclass
class ChunkRecord:
    chunk_id: str
    record_id: str
    module_id: str
    title: str
    catalog_area: str
    page_start: int
    page_end: int
    text: str


def clean_title(title: str) -> str:
    return re.sub(r"\s+", " ", title).strip()


def page_text(page: fitz.Page, strip_running_headers: bool = False) -> str:
    lines = []
    for line in page.get_text("text").splitlines():
        line = line.strip()
        if not line:
            continue
        if PAGE_FOOTER_RE.match(line):
            continue
        if line.startswith("Module manual for MSInf "):
            continue
        if strip_running_headers:
            if line in {
                "Computer Science",
                "MSInf",
                "Electives",
                "Applied Courses",
                "Master Thesis",
                "Labs, Seminars,",
                "Colloquiums",
            }:
                continue
            if line.startswith("Modules in the area"):
                continue
            if MODULE_HEADER_RE.match(line):
                continue
        lines.append(line)
    return "\n".join(lines)


def parse_toc(doc: fitz.Document) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    current_area = ""

    # The content pages are at the front. Stop once the examination regulation starts.
    for page_index in range(min(10, doc.page_count)):
        for raw_line in page_text(doc[page_index]).splitlines():
            line = raw_line.strip()
            match = TOC_ENTRY_RE.match(line)
            if match:
                entries.append(
                    {
                        "module_id": match.group("id"),
                        "title": clean_title(match.group("title")),
                        "page": int(match.group("page")),
                        "catalog_area": current_area,
                    }
                )
                continue

            if (
                line
                and not line.startswith("CONTENT")
                and not line.startswith("Module manual")
                and not line.startswith("Computer Science")
                and not line.startswith("MSInf")
                and not re.match(r"^Examination Regulation", line)
            ):
                heading = re.sub(r"\.{3,}.*$", "", line).strip()
                if heading and not heading.startswith("Modules in the area"):
                    current_area = clean_title(heading)

    return entries


def normalize_lines(text: str) -> list[str]:
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    lines: list[str] = []
    index = 0
    while index < len(raw_lines):
        line = raw_lines[index]
        if line == "•" and index + 1 < len(raw_lines):
            lines.append(f"• {raw_lines[index + 1]}")
            index += 2
            continue
        lines.append(line)
        index += 1
    return lines


def find_label_at(lines: list[str], index: int) -> tuple[str, int] | None:
    for label, key in FIELD_LABELS.items():
        parts = label.split("\n")
        if lines[index : index + len(parts)] == parts:
            return key, len(parts)
    return None


def parse_fields(text: str) -> dict[str, str]:
    field_lines = parse_field_lines(text)
    return {key: clean_title(" ".join(value)) for key, value in field_lines.items()}


def parse_field_lines(text: str) -> dict[str, list[str]]:
    lines = normalize_lines(text)
    fields: dict[str, list[str]] = {}
    current_key: str | None = None
    index = 0

    while index < len(lines):
        label = find_label_at(lines, index)
        if label and current_key == "exam_node" and label[0] != "offer_node":
            label = None
        if label and current_key == "offer_node":
            label = None
        if label:
            current_key, label_len = label
            fields.setdefault(current_key, [])
            index += label_len
            continue
        if current_key:
            fields[current_key].append(lines[index])
        index += 1

    return fields


def text_for_module(doc: fitz.Document, start_page: int, end_page: int, catalog_area: str) -> str:
    stripped_pages = []
    for index in range(start_page, end_page + 1):
        lines = normalize_lines(page_text(doc[index - 1], strip_running_headers=True))
        lines = [line for line in lines if line != catalog_area]
        stripped_pages.append("\n".join(lines))
    return "\n".join(stripped_pages)


def module_type_for_page(doc: fitz.Document, page_number: int) -> str:
    lines = normalize_lines(page_text(doc[page_number - 1]))
    for candidate in ("Electives", "Applied Courses", "Master Thesis"):
        if candidate in lines:
            return candidate
    for index in range(len(lines) - 1):
        if lines[index] == "Labs, Seminars," and lines[index + 1] == "Colloquiums":
            return "Labs, Seminars, Colloquiums"
    return ""


def make_record_id(source_name: str, module_id: str, title: str, page_start: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60]
    digest = hashlib.sha1(f"{source_name}:{module_id}:{page_start}:{title}".encode("utf-8")).hexdigest()[:10]
    return f"{module_id}-{page_start}-{slug}-{digest}"


def module_chunk_text(record: ModuleRecord) -> str:
    return clean_module_text(record)


def first_line(field_lines: dict[str, list[str]], key: str, default: str = "-") -> str:
    value = field_lines.get(key, [])
    return value[0] if value else default


def format_multiline_value(label: str, lines: list[str], indent_bullets: bool = False) -> list[str]:
    if not lines:
        return [f"{label}: -"]
    output = [f"{label}: {lines[0]}"]
    for line in lines[1:]:
        prefix = "\t\t" if indent_bullets and line.startswith("•") else ""
        output.append(f"{prefix}{line}")
    return output


def clean_module_text(record: ModuleRecord) -> str:
    fields = record.fields
    field_lines = record.field_lines
    module_name = fields.get("module_title", record.title)
    output = [
        f"type：{record.module_type or '-'}",
        f"Module name： {module_name}",
        f"Identifier: {record.module_id}",
        f"Version: {fields.get('version', '-')}",
        f"Duration (Semester): {fields.get('duration_semester', '-')}",
        f"Cycle (Semester): {fields.get('cycle_semester', '-')}",
        f"Valid from: {fields.get('valid_from', '-')}",
        f"Valid until: {fields.get('valid_until', '-')}",
        f"Module level: {fields.get('module_level', '-')}",
    ]
    output.extend(format_multiline_value("Content", field_lines.get("content", []), indent_bullets=True))
    output.append("Learning Objectives:")
    output.extend(field_lines.get("learning_outcomes", ["-"]))
    output.extend(format_multiline_value("Teaching and Learning Methods", field_lines.get("teaching_learning_methods", [])))
    output.append("")
    output.extend(format_multiline_value("Prerequisites", field_lines.get("study_specific_prerequisites", [])))
    output.append("")
    output.extend(format_multiline_value("Requirements", field_lines.get("recommended_requirements", [])))
    output.extend(format_multiline_value("References", field_lines.get("references", [])))
    output.append(f"Language: {fields.get('language', '-')}")
    output.extend(format_multiline_value("Examination Terms", field_lines.get("examination_terms", [])))
    output.extend(format_multiline_value("Miscellaneous", field_lines.get("miscellaneous", [])))
    output.extend(format_multiline_value("Module coordinator", field_lines.get("module_coordinator", [])))
    output.append(f"ECTS Credits: {fields.get('ects_credits', '-')}")
    output.append(f"Contact time (WSH): {fields.get('contact_time_wsh', '-')}")
    output.append(f"Examination duration (min): {fields.get('examination_duration_min', '-')}")
    output.append(f"Total hours (h): {fields.get('total_hours_h', '-')}")
    output.append(f"Contact hours (h): {fields.get('contact_hours_h', '-')}")
    output.append("")
    output.append(f"Self-study hours (h): {fields.get('self_study_hours_h', '-')}")
    output.append("")
    output.extend(
        [
            "Exam node:",
            "title:",
            "recommended semester (study start winter):",
            "recommended semester (study start summer):",
            "ECTS Credits:",
            "contact time (WSH):",
            "",
            "Offer node:",
            "title:",
            "recommended semester (study start winter):",
            "recommended semester (study start summer):",
            "ECTS Credits:",
            "contact time (WSH):",
        ]
    )
    return "\n".join(output).rstrip()


def compact_lines(lines: list[str]) -> str:
    return clean_title(" ".join(lines)) if lines else ""


def module_json_record(record: ModuleRecord) -> dict[str, object]:
    fields = record.fields
    field_lines = record.field_lines
    return {
        "identifier": record.module_id,
        "module name": fields.get("module_title", record.title),
        "type": record.module_type,
        "version": fields.get("version", ""),
        "duration_semester": fields.get("duration_semester", ""),
        "cycle_semester": fields.get("cycle_semester", ""),
        "valid_from": fields.get("valid_from", ""),
        "valid_until": fields.get("valid_until", ""),
        "module_level": fields.get("module_level", ""),
        "content": compact_lines(field_lines.get("content", [])),
        "learning_objectives": compact_lines(field_lines.get("learning_outcomes", [])),
        "teaching_and_learning_methods": compact_lines(field_lines.get("teaching_learning_methods", [])),
        "prerequisites": compact_lines(field_lines.get("study_specific_prerequisites", [])),
        "requirements": compact_lines(field_lines.get("recommended_requirements", [])),
        "references": compact_lines(field_lines.get("references", [])),
        "language": fields.get("language", ""),
        "examination_terms": compact_lines(field_lines.get("examination_terms", [])),
        "miscellaneous": compact_lines(field_lines.get("miscellaneous", [])),
        "module_coordinator": compact_lines(field_lines.get("module_coordinator", [])),
        "ects_credits": fields.get("ects_credits", ""),
        "contact_time_wsh": fields.get("contact_time_wsh", ""),
        "examination_duration_min": fields.get("examination_duration_min", ""),
        "total_hours_h": fields.get("total_hours_h", ""),
        "contact_hours_h": fields.get("contact_hours_h", ""),
        "self_study_hours_h": fields.get("self_study_hours_h", ""),
        "exam_node": compact_lines(field_lines.get("exam_node", [])),
        "offer_node": compact_lines(field_lines.get("offer_node", [])),
        "Examination Regulation Field": record.catalog_area
    }


def build_records(pdf_path: Path) -> tuple[list[ModuleRecord], list[ChunkRecord], dict[str, object]]:
    doc = fitz.open(pdf_path)
    toc_entries = parse_toc(doc)
    modules: list[ModuleRecord] = []
    chunks: list[ChunkRecord] = []

    for index, entry in enumerate(toc_entries):
        page_start = int(entry["page"])
        next_page = int(toc_entries[index + 1]["page"]) if index + 1 < len(toc_entries) else doc.page_count + 1
        page_end = max(page_start, next_page - 1)
        raw_text = text_for_module(doc, page_start, page_end, str(entry["catalog_area"]))
        field_lines = parse_field_lines(raw_text)
        fields = {key: clean_title(" ".join(value)) for key, value in field_lines.items()}
        module_id = str(entry["module_id"])
        title = clean_title(fields.get("module_title", str(entry["title"])).replace("(Compulsory elective subject)", ""))
        record_id = make_record_id(pdf_path.name, module_id, title, page_start)
        module = ModuleRecord(
            record_id=record_id,
            module_id=module_id,
            title=title,
            module_type=module_type_for_page(doc, page_start),
            catalog_area=str(entry["catalog_area"]),
            page_start=page_start,
            page_end=page_end,
            source_pdf=pdf_path.name,
            fields=fields,
            field_lines=field_lines,
            raw_text=raw_text,
        )
        chunk_text = module_chunk_text(module)
        chunk = ChunkRecord(
            chunk_id=f"{record_id}:module",
            record_id=record_id,
            module_id=module_id,
            title=title,
            catalog_area=module.catalog_area,
            page_start=page_start,
            page_end=page_end,
            text=chunk_text,
        )
        modules.append(module)
        chunks.append(chunk)

    summary = {
        "source_pdf": str(pdf_path),
        "source_name": pdf_path.name,
        "pdf_pages": doc.page_count,
        "module_occurrences": len(modules),
        "chunks": len(chunks),
        "chunking": "one retrieval chunk per module occurrence",
    }
    return modules, chunks, summary


def write_jsonl(path: Path, rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_modules_json(path: Path, modules: list[ModuleRecord]) -> None:
    records = [module_json_record(module) for module in modules]
    json.dumps(records, ensure_ascii=False)
    path.write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_sqlite(path: Path, modules: list[ModuleRecord], chunks: list[ChunkRecord], summary: dict[str, object]) -> None:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.execute(
        """
        CREATE TABLE documents (
            source_name TEXT PRIMARY KEY,
            source_pdf TEXT NOT NULL,
            pdf_pages INTEGER NOT NULL,
            module_occurrences INTEGER NOT NULL,
            chunks INTEGER NOT NULL,
            chunking TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE modules (
            record_id TEXT PRIMARY KEY,
            module_id TEXT NOT NULL,
            title TEXT NOT NULL,
            catalog_area TEXT,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            source_pdf TEXT NOT NULL,
            fields_json TEXT NOT NULL,
            field_lines_json TEXT NOT NULL,
            raw_text TEXT NOT NULL
        )
        """
    )
    con.execute(
        """
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            record_id TEXT NOT NULL,
            module_id TEXT NOT NULL,
            title TEXT NOT NULL,
            catalog_area TEXT,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            text TEXT NOT NULL,
            FOREIGN KEY(record_id) REFERENCES modules(record_id)
        )
        """
    )
    con.execute(
        "INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?)",
        (
            summary["source_name"],
            summary["source_pdf"],
            summary["pdf_pages"],
            summary["module_occurrences"],
            summary["chunks"],
            summary["chunking"],
        ),
    )
    con.executemany(
        "INSERT INTO modules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                module.record_id,
                module.module_id,
                module.title,
                module.catalog_area,
                module.page_start,
                module.page_end,
                module.source_pdf,
                json.dumps(module.fields, ensure_ascii=False, sort_keys=True),
                json.dumps(module.field_lines, ensure_ascii=False, sort_keys=True),
                module.raw_text,
            )
            for module in modules
        ],
    )
    con.executemany(
        "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                chunk.chunk_id,
                chunk.record_id,
                chunk.module_id,
                chunk.title,
                chunk.catalog_area,
                chunk.page_start,
                chunk.page_end,
                chunk.text,
            )
            for chunk in chunks
        ],
    )
    con.execute("CREATE INDEX idx_modules_module_id ON modules(module_id)")
    con.execute("CREATE INDEX idx_chunks_module_id ON chunks(module_id)")
    con.commit()
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, required=True, help="Path to RWTH module handbook PDF")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for processed outputs")
    args = parser.parse_args()

    pdf_path = args.pdf.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    modules, chunks, summary = build_records(pdf_path)
    write_modules_json(out_dir / "modules.json", modules)
    write_jsonl(out_dir / "modules.jsonl", (asdict(module) for module in modules))
    write_jsonl(out_dir / "chunks.jsonl", (asdict(chunk) for chunk in chunks))
    (out_dir / "ingestion_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    write_sqlite(out_dir / "module_handbook.sqlite", modules, chunks, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
