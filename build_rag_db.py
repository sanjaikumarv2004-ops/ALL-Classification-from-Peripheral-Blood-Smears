import argparse
import json
import re
import shutil
from pathlib import Path

from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_chroma import Chroma

PROJECT_ROOT = Path(__file__).resolve().parent
CORPUS_DIR = PROJECT_ROOT / "corpus"
DB_DIR = PROJECT_ROOT / "rag_db"
COLLECTION_NAME = "hematopathology_corpus"
EMBED_MODEL = "nomic-embed-text"
OLLAMA_BASE_URL = "http://localhost:11434"

PDF_CORPUS = {
    "1-Fifth-Edition-of-WHO-Classification.pdf": "who",
    "2-International-Consensus-Classificaton-of-Myeloid-Neoplasms.pdf": "icc",
    "3-Synoptic-Reporting-of-Peripheral-Blood-Smears.pdf": "synoptic",
    "5-Flow-Cytometry-of-BLL-cells.pdf": "flow_cytometry",
}
TABLE_CORPUS = "4-nc_ratios_table.md"

HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+\S")


def _looks_like_heading(line):
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return False
    if NUMBERED_HEADING.match(stripped):
        return True
    letters = [c for c in stripped if c.isalpha()]
    if len(letters) >= 4 and all(c.isupper() for c in letters):
        return True
    return False


def _inject_markdown_headers(text):
    lines = text.splitlines()
    out = []
    for line in lines:
        if _looks_like_heading(line) and not line.strip().startswith("#"):
            out.append(f"## {line.strip()}")
        else:
            out.append(line)
    return "\n".join(out)


def load_guideline_pdf(pdf_path, category):
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    for page in pages:
        page.metadata["category"] = category
        page.metadata["doc_type"] = "guideline"
    return pages


def chunk_guideline_page(page):
    source = page.metadata.get("source")
    page_no = page.metadata.get("page")
    category = page.metadata.get("category")

    header_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=HEADERS_TO_SPLIT_ON)
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )

    try:
        sections = header_splitter.split_text(_inject_markdown_headers(page.page_content))
    except Exception:
        sections = [Document(page_content=page.page_content)]

    chunks = []
    for section in sections:
        headers = " > ".join(
            v for k, v in section.metadata.items() if k in ("h1", "h2", "h3") and v
        )
        body = size_splitter.split_text(section.page_content)
        for piece in body:
            text = piece.strip()
            if not text:
                continue
            chunks.append(Document(
                page_content=text,
                metadata={
                    "source": source,
                    "page": page_no,
                    "category": category,
                    "doc_type": "guideline",
                    "section": headers,
                },
            ))
    return chunks


def load_nc_ratio_table(md_path):
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    title = ""
    source_line = ""
    description = ""
    for line in lines:
        low = line.strip().lower()
        if line.strip().startswith("# "):
            title = line.strip().lstrip("# ").strip()
        elif low.startswith("**source"):
            source_line = line.strip()
        elif low.startswith("**description"):
            description = line.strip()

    table_lines = [ln for ln in lines if ln.strip().startswith("|")]
    documents = []

    header_context = "\n".join(filter(None, [title, source_line, description]))
    if header_context:
        documents.append(Document(
            page_content=header_context,
            metadata={
                "source": md_path.name,
                "category": "nc_ratio_table",
                "doc_type": "table_context",
                "chunk_type": "table_context",
            },
        ))

    if table_lines:
        header_cells = [c.strip() for c in table_lines[0].strip().strip("|").split("|")]
        for row in table_lines[2:]:
            cells = [c.strip() for c in row.strip().strip("|").split("|")]
            if len(cells) != len(header_cells):
                continue
            record = " | ".join(f"{h}: {c}" for h, c in zip(header_cells, cells))
            documents.append(Document(
                page_content=f"[{title}]\n{record}",
                metadata={
                    "source": md_path.name,
                    "category": "nc_ratio_table",
                    "doc_type": "table_row",
                    "chunk_type": "table_row",
                    "cell_type": cells[0],
                },
            ))

    documents.append(Document(
        page_content=text.strip(),
        metadata={
            "source": md_path.name,
            "category": "nc_ratio_table",
            "doc_type": "table_full",
            "chunk_type": "table_full",
        },
    ))
    return documents


def build_documents():
    documents = []
    stats = []
    for filename, category in PDF_CORPUS.items():
        pdf_path = CORPUS_DIR / filename
        if not pdf_path.exists():
            raise FileNotFoundError(f"Missing corpus file: {pdf_path}")
        pages = load_guideline_pdf(pdf_path, category)
        chunks = []
        for page in pages:
            chunks.extend(chunk_guideline_page(page))
        documents.extend(chunks)
        stats.append((filename, len(pages), len(chunks)))

    table_path = CORPUS_DIR / TABLE_CORPUS
    if not table_path.exists():
        raise FileNotFoundError(f"Missing corpus file: {table_path}")
    table_docs = load_nc_ratio_table(table_path)
    documents.extend(table_docs)
    stats.append((TABLE_CORPUS, 1, len(table_docs)))

    return documents, stats


def get_embeddings():
    return OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_BASE_URL)


def build_vector_store(documents, persist_dir, collection, reset, batch_size=64):
    persist_dir = Path(persist_dir)
    if reset and persist_dir.exists():
        shutil.rmtree(persist_dir)
    persist_dir.mkdir(parents=True, exist_ok=True)

    embeddings = get_embeddings()
    
    # Initialize Chroma store with the first batch
    print(f"Embedding {len(documents)} chunks in batches of {batch_size}...")
    vector_store = Chroma(
        collection_name=collection,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )
    
    for i in range(0, len(documents), batch_size):
        batch = documents[i : i + batch_size]
        print(f"Processing batch {i // batch_size + 1} / {(len(documents) + batch_size - 1) // batch_size} ({len(batch)} chunks)...")
        vector_store.add_documents(batch)
        
    return vector_store


def main():
    parser = argparse.ArgumentParser(description="Build the ChromaDB RAG index from the hematopathology corpus")
    parser.add_argument("--persist-dir", default=str(DB_DIR), help="ChromaDB persistence directory")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="ChromaDB collection name")
    parser.add_argument("--rebuild", action="store_true", help="Delete the existing DB directory and rebuild")
    parser.add_argument("--dry-run", action="store_true", help="Report chunking stats without embedding")
    args = parser.parse_args()

    print("Loading and chunking corpus...")
    documents, stats = build_documents()

    print(f"\n{'='*64}")
    print("CORPUS CHUNKING SUMMARY")
    print(f"{'='*64}")
    for name, pages, chunks in stats:
        print(f"{name:<62} pages/sections: {pages:<4} chunks: {chunks}")
    print(f"{'-'*64}")
    print(f"Total chunks: {len(documents)}")

    categories = {}
    for doc in documents:
        categories[doc.metadata.get("category")] = categories.get(doc.metadata.get("category"), 0) + 1
    print("Chunks by category:")
    for category, count in sorted(categories.items()):
        print(f"  {category:<20} {count}")

    if args.dry_run:
        print("\n[dry-run] Skipping embeddings and vector store build.")
        return

    persist_dir = Path(args.persist_dir)
    if persist_dir.exists() and not args.rebuild:
        print(f"\nVector store already exists at {persist_dir}.")
        print("Re-run with --rebuild to wipe and rebuild.")
        return

    print(f"\nEmbedding {len(documents)} chunks with {EMBED_MODEL} and writing to {persist_dir}...")
    build_vector_store(documents, persist_dir, args.collection, args.rebuild)
    print(f"Done. Collection '{args.collection}' stored in {persist_dir}.")


if __name__ == "__main__":
    main()
