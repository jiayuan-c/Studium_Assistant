import re
import chromadb
from chromadb.utils import embedding_functions

CHROMA_DIR = "vector_db"
COLLECTION_NAME = "modulhandbuch"

def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

    return collection

# Extract module code from the question using regex
def extract_module_code(question):
    match = re.search(r"\b(PB|WP\s*\d+|P\s*\d+)\b", question, re.IGNORECASE)

    if not match:
        return None

    module_code = match.group(1).upper()
    module_code = module_code.replace(" ", "")

    return module_code

# Retrieves documents that match the module code exactly.
def retrieve_by_module_code(module_code):
    collection = get_collection()

    data = collection.get(
        include=["documents", "metadatas"]
    )

    retrieved_modules = []

    for document, metadata in zip(data["documents"], data["metadatas"]):
        module_name = metadata["module_name"]

        if module_name.upper().startswith(module_code):
            retrieved_modules.append({
                "text": document,
                "module_name": metadata["module_name"],
                "source_file": metadata["source_file"],
                "start_page": metadata["start_page"],
                "end_page": metadata["end_page"],
                "distance": 0.0,
            })

    return retrieved_modules

# Retrieves documents based on semantic similarity to the question.
def retrieve_semantic(question, top_k=3):
    collection = get_collection()

    results = collection.query(
        query_texts=[question],
        n_results=top_k
    )

    retrieved_modules = []

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    for document, metadata, distance in zip(documents, metadatas, distances):
        retrieved_modules.append({
            "text": document,
            "module_name": metadata["module_name"],
            "source_file": metadata["source_file"],
            "start_page": metadata["start_page"],
            "end_page": metadata["end_page"],
            "distance": distance,
        })

    return retrieved_modules

def retrieve(question, top_k=3):
    module_code = extract_module_code(question)

    if module_code:
        exact_results = retrieve_by_module_code(module_code)

        if exact_results:
            return exact_results

    return retrieve_semantic(question, top_k=top_k)

if __name__ == "__main__":
    question = input("Question: ")

    results = retrieve(question)

    for index, result in enumerate(results, start=1):
        print("\n" + "=" * 80)
        print(f"Result {index}")
        print("Module:", result["module_name"])
        print("Source:", result["source_file"])
        print("Pages:", result["start_page"], "-", result["end_page"])
        print("Distance:", result["distance"])
        print("Text preview:")
        print(result["text"][:1000])
