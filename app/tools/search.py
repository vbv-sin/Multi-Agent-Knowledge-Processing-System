"""
Tool: search_documents
Semantic search over the ingested census document vector store.
Returns ranked chunks with source + page citations.
"""

from __future__ import annotations
import os
from langchain_core.tools import tool
from app.models.schemas import SearchInput, SearchOutput, Chunk

# Lazy import so the vector store is only loaded when actually used
_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        from app.retrieval.vectorstore import get_vectorstore
        _vectorstore = get_vectorstore()
    return _vectorstore


def _keyword_pages(query, limit=4):
    """Whole pages that share the rarest words with the question."""
    import math, re
    from pathlib import Path
    pages = []
    for f in Path(os.environ.get("DOCS_DIR", "data/documents")).rglob("*.md"):
        parts = re.split(r"(?m)^## Page (\d+)$", f.read_text(errors="ignore"))
        for num, text in zip(parts[1::2], parts[2::2]):
            pages.append((f.name, int(num), text.strip(), set(re.findall(r"[a-z]{3,}", text.lower()))))
    words = set(re.findall(r"[a-z]{3,}", query.lower())) - {"what", "was", "the", "for", "and", "how", "many", "which", "give", "tell"}
    weight = {w: math.log(1 + len(pages) / (1 + sum(w in pg[3] for pg in pages))) for w in words}
    scored = [(sum(weight[w] for w in words & pg[3]), pg) for pg in pages]
    scored = sorted([x for x in scored if x[0] > 0], key=lambda x: -x[0])[:limit]
    return [Chunk(chunk_id=f"{n}-p{num}", source_file=n, page_number=num, text=t[:3500], score=0.0).model_dump()
            for _, (n, num, t, _w) in scored]


@tool("search_documents", args_schema=SearchInput)
def search_documents(query: str, top_k: int = 5) -> dict:
    """
    Search the census document corpus for chunks relevant to the query.
    Returns text chunks with source file, page number, and similarity score.
    Always use this before making any factual claim about the census data.
    """
    # Coerce top_k — LLM sometimes passes a string instead of int
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        top_k = 5
 
    top_k = max(1, min(top_k, 20))
    vs = _get_vectorstore()
    results = vs.similarity_search_with_score(query, k=top_k)

    chunks = []
    for i, (doc, score) in enumerate(results):
        chunks.append(
            Chunk(
                chunk_id=doc.metadata.get("chunk_id", f"chunk_{i}"),
                source_file=doc.metadata.get("source_file", "unknown"),
                page_number=int(doc.metadata.get("page_number", 0)),
                text=doc.page_content,
                score=float(score),
            ).model_dump()
        )

    chunks = _keyword_pages(query) + chunks[:2]
    return SearchOutput(chunks=chunks, query_used=query).model_dump()
