"""Step 1 Indexing: load -> split -> embed -> store."""
from pathlib import Path

from langchain_core.documents import Document

RAW_DIR = Path("data/raw")


def load_docs() -> list[Document]:
    """Read each .md file and turn it into a LangChain Document (text + metadata)."""
    docs = []
    for path in sorted(RAW_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        docs.append(Document(page_content=text, metadata={"source": path.name}))
    return docs

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def split_docs(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )
    return splitter.split_documents(docs)


if __name__ == "__main__":
    docs = load_docs()
    chunks = split_docs(docs)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    print(chunks[5].metadata)
    print(chunks[5].page_content[:200])