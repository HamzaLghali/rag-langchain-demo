"""Étapes ② Retrieval et ③ Génération, reliées avec LCEL.

Usage : python src/rag_chain.py "How do I split documents into chunks?"
"""
import sys

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

load_dotenv()

DB_DIR = "chroma_db"
COLLECTION = "langchain_docs"
EMBED_MODEL = "text-embedding-3-small"  # DOIT être le même qu'à l'ingestion
CHAT_MODEL = "gpt-6-luna"               # le moins cher (prix vérifiés le 17/12/2026)
K = 4

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about LangChain using ONLY the context below.\n"
     "Cite the sources you used in square brackets, e.g. [chunking.md].\n"
     "If the context does not contain the answer, reply exactly: I don't know.\n\n"
     "Context:\n{context}"),
    ("human", "{question}"),
])


def get_retriever(k: int = K):
    vs = Chroma(
        collection_name=COLLECTION,
        embedding_function=OpenAIEmbeddings(model=EMBED_MODEL),
        persist_directory=DB_DIR,
    )
    return vs.as_retriever(search_kwargs={"k": k})


def format_docs(docs: list[Document]) -> str:
    """Colle les chunks en un seul texte, chacun précédé de sa source."""
    return "\n\n".join(f"[{d.metadata['source']}]\n{d.page_content}" for d in docs)


def build_chain(retriever, llm):
    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | PROMPT
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "How do I split documents into chunks?"
    retriever = get_retriever()

    print("Chunks retrouvés :")
    for d in retriever.invoke(question):
        print(" -", d.metadata["source"], "|", d.page_content[:70].replace("\n", " "))

    chain = build_chain(retriever, ChatOpenAI(model=CHAT_MODEL))
    print("\nRéponse :\n" + chain.invoke(question))
