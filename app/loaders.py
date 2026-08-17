"""
Turns raw inputs (files, URLs, CSVs) into LangChain `Document` objects,
then splits them into chunks ready for embedding.

Only two public functions matter to the rest of the app:
    load_source(...)   -> list[Document]   (raw, unsplit)
    split_documents(docs) -> list[Document] (chunked)
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd
from langchain_community.document_loaders import (
    Docx2txtLoader,
    PyPDFLoader,
    TextLoader,
    WebBaseLoader,
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

logger = logging.getLogger(__name__)

# extension -> loader class
FILE_LOADERS = {
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
}

SUPPORTED_EXTENSIONS = set(FILE_LOADERS) | {".csv", ".tsv", ".xlsx"}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _doc_id(source: str) -> str:
    """Stable id for a source, so re-ingesting can replace instead of duplicate."""
    return hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]


def _stamp(docs: list[Document], *, source: str, kind: str) -> list[Document]:
    """Attach consistent metadata to every document."""
    doc_id = _doc_id(source)
    for d in docs:
        d.metadata.update(
            {
                "source": source,
                "source_type": kind,
                "doc_id": doc_id,
                # PyPDFLoader gives 0-based "page"; make it human-readable
                "page": d.metadata.get("page", 0) + 1 if "page" in d.metadata else None,
            }
        )
    return docs


# --------------------------------------------------------------------------
# individual loaders
# --------------------------------------------------------------------------
def load_file(path: str | Path) -> list[Document]:
    """PDF / DOCX / TXT / MD from local disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    ext = path.suffix.lower()
    loader_cls = FILE_LOADERS.get(ext)
    if loader_cls is None:
        raise ValueError(f"Unsupported file type: {ext}")

    kwargs = {"encoding": "utf-8"} if loader_cls is TextLoader else {}
    docs = loader_cls(str(path), **kwargs).load()
    return _stamp(docs, source=path.name, kind=ext.lstrip("."))


def load_url(url: str) -> list[Document]:
    """Fetch a web page and strip it down to readable text."""
    loader = WebBaseLoader(
        web_paths=[url],
        requests_kwargs={"timeout": 30, "headers": {"User-Agent": "rag-bot/1.0"}},
    )
    docs = loader.load()
    for d in docs:
        # collapse the whitespace soup that HTML scraping leaves behind
        d.page_content = "\n".join(
            line.strip() for line in d.page_content.splitlines() if line.strip()
        )
    return _stamp(docs, source=url, kind="url")


def load_tabular(path: str | Path, *, text_columns: list[str] | None = None) -> list[Document]:
    """
    CSV / TSV / XLSX -> one Document per row.

    Each row becomes "col: value" lines, which embeds far better than raw CSV.
    `text_columns` limits which columns are embedded (the rest still go to metadata).
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".xlsx":
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path, sep="\t" if ext == ".tsv" else ",")

    df = df.fillna("")
    cols = text_columns or list(df.columns)

    docs: list[Document] = []
    for i, row in df.iterrows():
        body = "\n".join(f"{c}: {row[c]}" for c in cols if str(row[c]).strip())
        if not body:
            continue
        docs.append(
            Document(
                page_content=body,
                metadata={"row": int(i) + 1, "columns": ", ".join(cols)},
            )
        )
    return _stamp(docs, source=path.name, kind="tabular")


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------
def load_source(source: str | Path, *, text_columns: list[str] | None = None) -> list[Document]:
    """Dispatch to the right loader based on what `source` looks like."""
    s = str(source)

    if s.startswith(("http://", "https://")):
        return load_url(s)

    ext = Path(s).suffix.lower()
    if ext in {".csv", ".tsv", ".xlsx"}:
        return load_tabular(s, text_columns=text_columns)
    return load_file(s)


def split_documents(docs: list[Document]) -> list[Document]:
    """
    Chunk documents using token counts (not characters) so chunk_size lines up
    with what the model actually sees.
    """
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    for i, c in enumerate(chunks):
        c.metadata["chunk_index"] = i

    logger.info("split %d documents into %d chunks", len(docs), len(chunks))
    return chunks


if __name__ == "__main__":
    # smoke test:  python -m app.loaders <path-or-url>
    import sys

    logging.basicConfig(level=logging.INFO)
    target = sys.argv[1]
    raw = load_source(target)
    chunks = split_documents(raw)
    print(f"{len(raw)} docs -> {len(chunks)} chunks")
    print("-" * 60)
    print(chunks[0].page_content[:500])
    print("-" * 60)
    print(chunks[0].metadata)