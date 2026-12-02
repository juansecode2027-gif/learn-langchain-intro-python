"""Agente RAG del manual de empleados (bonus_rag.ipynb) listo para Studio y Agent Chat.

Se registra en langgraph.json como el grafo "rag".
Embeddings: Voyage AI (requiere VOYAGE_API_KEY en el .env).
"""

from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings

HERE = Path(__file__).parent
load_dotenv(HERE / "../../.env")

PDF = HERE / "resources" / "acmecorp-employee-handbook.pdf"
# Copia local de los vectores: evita volver a pedirle a Voyage los embeddings
# del manual cada vez que el servidor arranca o recarga (el plan gratuito
# permite pocas solicitudes por minuto).
CACHE = HERE / "resources" / "handbook_vectors.json"

embeddings = VoyageAIEmbeddings(model="voyage-4")

if CACHE.exists():
    vector_store = InMemoryVectorStore.load(str(CACHE), embeddings)
else:
    documents = PyPDFLoader(str(PDF)).load()
    splits = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=200, add_start_index=True
    ).split_documents(documents)
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(documents=splits)
    vector_store.dump(str(CACHE))


@tool
def search_handbook(query: str) -> str:
    """Search the employee handbook for information"""
    results = vector_store.similarity_search(query, k=2)
    return "\n\n---\n\n".join(r.page_content for r in results)


agent = create_agent(
    model="claude-haiku-5-5",
    tools=[search_handbook],
    system_prompt=(
        "You are a helpful agent that answers questions about the AcmeCorp employee handbook. "
        "Always search the handbook before answering. Answer only with what the handbook says. "
        "If the handbook does not contain the answer, say so clearly and do not guess. "
        "Reply in the user's language."
    ),
)
