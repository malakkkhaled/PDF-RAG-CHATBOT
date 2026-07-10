import os
import sys
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

VECTORSTORE_DIR = "vectorstore"
EMBEDDING_MODEL = "models/gemini-embedding-001"


def load_pdf(file_path: str):
    """Load the PDF and turn it into a list of pages (Documents)."""
    print(f"[1/4] Loading file: {file_path}")
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    print(f"      Loaded {len(pages)} page(s)")
    return pages


def split_documents(pages):
    """Split the pages into smaller chunks suitable for embeddings."""
    print("[2/4] Splitting text into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)
    print(f"      Created {len(chunks)} chunk(s)")
    return chunks


def build_vectorstore(chunks, save_name: str):
    """Convert the chunks into embeddings and store them in FAISS."""
    print("[3/4] Converting chunks to embeddings (this may take a moment)...")
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)
    vectorstore = FAISS.from_documents(chunks, embeddings)

    save_path = os.path.join(VECTORSTORE_DIR, save_name)
    print(f"[4/4] Saving vector store to: {save_path}")
    vectorstore.save_local(save_path)
    print("Done! The document is ready to be queried.")
    return vectorstore


def main():
    if len(sys.argv) < 2:
        print("Usage: python ingest.py path/to/file.pdf")
        sys.exit(1)

    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        sys.exit(1)

    if not os.getenv("GOOGLE_API_KEY"):
        print("Set GOOGLE_API_KEY in your .env file first")
        sys.exit(1)

    os.makedirs(VECTORSTORE_DIR, exist_ok=True)

    save_name = os.path.splitext(os.path.basename(file_path))[0]

    pages = load_pdf(file_path)
    chunks = split_documents(pages)
    build_vectorstore(chunks, save_name)


if __name__ == "__main__":
    main()