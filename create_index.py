import os
from config import PDF_DIRECTORY
from pdf_loader import load_pdfs_from_directory
from rag_engine import create_vector_db

# =============================================================
# Configuration
# =============================================================
FAISS_INDEX_PATH = "faiss_index"


def build_and_save_index():
    """
    Loads documents, creates the vector database, and saves it to disk.
    """
    print("Starting index creation process...")

    # 1. Load PDF documents
    print(f"Loading documents from directory: {PDF_DIRECTORY}")
    documents = load_pdfs_from_directory(PDF_DIRECTORY)
    if not documents:
        print("No documents loaded. Exiting.")
        return

    # 2. Create FAISS vector database from documents
    print("Creating FAISS vector database. This may take a while...")
    db = create_vector_db(documents)

    # 3. Save the FAISS index to a local path
    print(f"Saving FAISS index to: {FAISS_INDEX_PATH}")
    db.save_local(FAISS_INDEX_PATH)

    print("\n✅ Index creation complete!")
    print(f"FAISS index is saved in the '{FAISS_INDEX_PATH}' directory.")


if __name__ == "__main__":
    build_and_save_index()