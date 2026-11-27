import json
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "documents.json"

def load_documents(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def format_chunk(doc):
    return f"[Source: {doc['filename']}, Page {doc['page']}] {doc['text']}"

def source_id(doc):
    return f"{doc['filename']}|{doc['page']}"
