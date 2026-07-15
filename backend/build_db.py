"""
build_db.py
-----------
One-time (re-run only when PDFs change) script that builds the vector
database for the Medical Health RAG Chatbot.

Pipeline:

    PDF  -->  Markdown  -->  Chunk Markdown  -->  Embeddings  -->  ChromaDB

Run it from the backend/ folder:

    python build_db.py
"""

import os
import glob

import pymupdf4llm
import chromadb
from sentence_transformers import SentenceTransformer


# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
MARKDOWN_DIR = os.path.join(BASE_DIR, "markdown")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")

EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
COLLECTION_NAME = "medical_docs"

CHUNK_SIZE = 800       # target characters per chunk
CHUNK_OVERLAP = 150    # characters of overlap between consecutive chunks


# ----------------------------------------------------------------------
# STEP 1: Convert a single PDF into per-page Markdown text
# ----------------------------------------------------------------------
def pdf_to_markdown_pages(pdf_path: str):
    """
    Uses pymupdf4llm to convert a PDF into Markdown, keeping track of the
    page number for every piece of text (needed later so we can show
    the user which page an answer came from).

    Returns a list of dicts: [{"page": 1, "text": "..."}, ...]
    """
    page_chunks = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)

    pages = []
    for chunk in page_chunks:
        page_number = chunk["metadata"].get("page", 0) + 1  # make it 1-indexed
        pages.append({"page": page_number, "text": chunk["text"]})
    return pages


# ----------------------------------------------------------------------
# STEP 2: Split markdown text into overlapping chunks
# ----------------------------------------------------------------------
def split_into_chunks(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """
    Simple, readable chunker: splits on paragraph breaks first, then
    greedily packs paragraphs into windows of ~chunk_size characters,
    carrying a bit of overlap into the next chunk for context continuity.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    current = ""

    for para in paragraphs:
        if len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}" if current else para
        else:
            if current:
                chunks.append(current)
            # start new chunk, carrying overlap from the end of the last one
            overlap_text = current[-overlap:] if current else ""
            current = f"{overlap_text}\n\n{para}" if overlap_text else para

    if current:
        chunks.append(current)

    # very long single paragraphs (rare) get hard-split as a fallback
    final_chunks = []
    for c in chunks:
        if len(c) <= chunk_size * 1.5:
            final_chunks.append(c)
        else:
            for i in range(0, len(c), chunk_size - overlap):
                final_chunks.append(c[i:i + chunk_size])

    return final_chunks


# ----------------------------------------------------------------------
# MAIN PIPELINE
# ----------------------------------------------------------------------
def main():
    os.makedirs(MARKDOWN_DIR, exist_ok=True)
    os.makedirs(CHROMA_DIR, exist_ok=True)

    pdf_paths = sorted(glob.glob(os.path.join(DOCS_DIR, "*.pdf")))
    if not pdf_paths:
        print(f"No PDFs found in {DOCS_DIR}. Add your medical PDFs there and re-run.")
        return

    print(f"Found {len(pdf_paths)} PDF(s). Loading embedding model '{EMBED_MODEL_NAME}'...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)

    client = chromadb.PersistentClient(path=CHROMA_DIR)
    # start fresh every time this script runs, so re-running never duplicates data
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    all_ids, all_texts, all_embeddings, all_metadatas = [], [], [], []

    for pdf_path in pdf_paths:
        file_name = os.path.basename(pdf_path)
        print(f"\nProcessing {file_name} ...")

        pages = pdf_to_markdown_pages(pdf_path)

        # Save the full markdown (all pages concatenated) for reference
        md_path = os.path.join(MARKDOWN_DIR, file_name.replace(".pdf", ".md"))
        with open(md_path, "w", encoding="utf-8") as f:
            for page in pages:
                f.write(f"\n\n<!-- Page {page['page']} -->\n\n{page['text']}")
        print(f"  Saved markdown -> {md_path}")

        # Chunk each page's markdown separately so page numbers stay accurate
        doc_chunk_count = 0
        for page in pages:
            chunks = split_into_chunks(page["text"])
            for chunk_text in chunks:
                if len(chunk_text.strip()) < 20:
                    continue  # skip near-empty chunks (e.g. blank pages)

                chunk_id = f"{file_name}_p{page['page']}_{doc_chunk_count}"
                all_ids.append(chunk_id)
                all_texts.append(chunk_text)
                all_metadatas.append({"source": file_name, "page": page["page"]})
                doc_chunk_count += 1

        print(f"  Created {doc_chunk_count} chunks")

    print(f"\nEmbedding {len(all_texts)} chunks with '{EMBED_MODEL_NAME}'...")
    all_embeddings = embed_model.encode(
        all_texts, show_progress_bar=True, normalize_embeddings=True
    ).tolist()

    print("Writing to ChromaDB...")
    # ChromaDB add() has a batch size limit, so insert in batches to be safe
    BATCH = 200
    for i in range(0, len(all_ids), BATCH):
        collection.add(
            ids=all_ids[i:i + BATCH],
            documents=all_texts[i:i + BATCH],
            embeddings=all_embeddings[i:i + BATCH],
            metadatas=all_metadatas[i:i + BATCH],
        )

    print(f"\nDone! Stored {len(all_ids)} chunks from {len(pdf_paths)} document(s) in '{CHROMA_DIR}'.")


if __name__ == "__main__":
    main()
