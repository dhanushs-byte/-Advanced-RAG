import re
from .store import format_chunk, source_id

CITATION_RE = re.compile(r"\[([^\[\],]+),\s*p\.\s*(\d+)\]", re.IGNORECASE)

def build_context(chunks):
    return "\n".join(format_chunk(x["document"] if "document" in x else x) for x in chunks)

def validate_citations(answer, retrieved_chunks):
    valid = {source_id(x["document"] if "document" in x else x) for x in retrieved_chunks}
    found = CITATION_RE.findall(answer)
    checked = []
    for filename, page in found:
        key = f"{filename.strip()}|{int(page)}"
        checked.append({"citation": f"[{filename}, p.{page}]", "valid": key in valid})
    return {
        "citations": checked,
        "fake_citations": [x["citation"] for x in checked if not x["valid"]],
        "all_valid": all(x["valid"] for x in checked),
    }

def sources_list(chunks):
    seen, result = set(), []
    for item in chunks:
        doc = item["document"] if "document" in item else item
        key = source_id(doc)
        if key not in seen:
            seen.add(key)
            result.append({"filename": doc["filename"], "page": doc["page"]})
    return result
