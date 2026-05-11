from pathlib import Path
import fitz
import json
import chromadb
from chromadb.utils import embedding_functions

PDF_DIR = Path('data/raw_pdfs')
PROCESSED_DIR = Path("data/processed")
MIN_MODULE_PAGE = 4 # start module parsing from page 4
CHROMA_DIR = "vector_db"
COLLECTION_NAME = "modulhandbuch"

# Remove header and footer from the text
def clean_text(text):
    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if "LUDWIG-MAXIMILIANS" in line:
            continue

        if line.startswith("Stand"):
            continue

        if line.startswith("Seite"):
            continue

        cleaned_lines.append(line)

    return "\n". join(cleaned_lines)  

# Identify German umlauts correctly
def normalize_text(text):
    replacements = {
        "a¨": "ä",
        "o¨": "ö",
        "u¨": "ü",
        "A¨": "Ä",
        "O¨": "Ö",
        "U¨": "Ü",
        "¨a": "ä",
        "¨o": "ö",
        "¨u": "ü",
        "¨A": "Ä",
        "¨O": "Ö",
        "¨U": "Ü",
    }

    for wrong, correct in replacements.items():
        text = text.replace(wrong, correct)

    return text

# Load PDFs and extract text in the unit of Module
def load_pdfs():
    pages = []

    for pdf_path in PDF_DIR.glob('*.pdf'):
        pdf = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf, start = 1):
            text = clean_text(page.get_text())
            text = normalize_text(text)

            if text:
                pages.append({
                    "text": text,
                    "source_file": pdf_path.name,
                    "page": page_number,
                })
    return pages

# Identify module headings and create documents for each module
def is_module_heading(line):
    return line.strip().startswith("Modul:")

# Clean the module name by removing "Modul:" prefix and extra whitespace
def clean_module_name(line):
    name = line.strip()

    if name.startswith("Modul:"):
        name = name.replace("Modul:", "", 1).strip()
    return name

# Create module documents by grouping pages under each module heading
def create_module_documents(pages):
    modules = []
    current_module = None

    for page in pages:
        if page["page"] < MIN_MODULE_PAGE:
            continue
        lines = page["text"].splitlines()

        for line in lines:
            if is_module_heading(line):
                if current_module is not None:
                    current_module['text'] = "\n".join(current_module['lines'])
                    modules.append(current_module)

                current_module = {
                    "module_name": clean_module_name(line),
                    "source_file": page["source_file"],
                    "start_page": page["page"],
                    "end_page": page["page"],
                    "lines": [line],
                }
            else:
                if current_module is not None:
                    current_module["lines"].append(line)
                    current_module["end_page"] = page["page"]
    
    if current_module is not None:
        current_module["text"] = "\n".join(current_module["lines"])
        modules.append(current_module)

    for index, module in enumerate(modules):
        module['id'] = f"{module['source_file']}_module_{index}"
        del module["lines"]
    
    return modules
    chunks = []

    for page in pages:
        page_chunks = chunk_text(page['text'])
        
        for chunk_idx, chunk in enumerate(page_chunks):
            chunk_id = (
                f"{page['source_file']}"
                f"_p{page['page']}"
                f"_c{chunk_idx}"
            )
            
            chunks.append({
                "id": chunk_id,
                "text": chunk,
                "source_file": page['source_file'],
                "page": page['page'],
            })

    return chunks

# Save the module documents to a JSON file
def save_modules_json(modules):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_path = PROCESSED_DIR / "modules.json"

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(modules, f, ensure_ascii=False, indent=2)

    print(f"Saved module documents to {output_path}")

def save_modules_to_chroma(modules):
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

    collection.add(
        ids=[module["id"] for module in modules],
        documents=[module["text"] for module in modules],
        metadatas=[
            {
                "module_name": module["module_name"],
                "source_file": module["source_file"],
                "start_page": module["start_page"],
                "end_page": module["end_page"],
            }
            for module in modules
        ]
    )

    print(f"Saved {len(modules)} module documents to Chroma")

if __name__ == "__main__":
    pages = load_pdfs()
    modules = create_module_documents(pages)
    
    print(f"Loaded {len(pages)} pages from PDFs.")
    print(f"Created {len(modules)} modules.")

    save_modules_json(modules)
    save_modules_to_chroma(modules)
