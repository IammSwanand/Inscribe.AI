# search.py
import os
from pathlib import Path
import chromadb
from typing import List, Optional
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
try:
    from langchain_classic.chains import RetrievalQA
    from langchain_classic.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
    from langchain_classic.retrievers.document_compressors import LLMChainExtractor
except ImportError:
    from langchain.chains import RetrievalQA
    from langchain.retrievers import MultiQueryRetriever, ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

COLLECTION_NAME = "legal_docs"

_hf_embeddings = None


def get_embeddings():
    global _hf_embeddings
    if _hf_embeddings is None:
        _hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return _hf_embeddings


class CitationMetadataEnricher(BaseRetriever):
    """Retriever wrapper that guarantees source_file and page metadata exist on every chunk."""
    base_retriever: BaseRetriever

    def _get_relevant_documents(
        self, query: str, *, run_manager: Optional[CallbackManagerForRetrieverRun] = None
    ) -> List[Document]:
        config = {"callbacks": run_manager.get_child()} if run_manager else None
        docs = self.base_retriever.invoke(query, config=config)
        enriched_docs = []
        for doc in docs:
            meta = dict(doc.metadata) if doc.metadata else {}
            if "source_file" not in meta:
                meta["source_file"] = meta.get("source", "Unknown Document")
            if "page" not in meta:
                meta["page"] = meta.get("page_number", 1)
            enriched_docs.append(Document(page_content=doc.page_content, metadata=meta))
        return enriched_docs


def get_retrieval_qa(model_name="openai/gpt-oss-20b"):
    """Return RetrievalQA chain using Groq LLM with citations and compression."""
    chroma_dir = os.getenv("CHROMA_PERSIST_DIR", str(BASE_DIR / "chroma_db"))
    groq_api_key = os.getenv("GROQ_API_KEY")

    client = chromadb.PersistentClient(path=chroma_dir)
    client.get_or_create_collection(name=COLLECTION_NAME)

    vectordb = Chroma(
        persist_directory=chroma_dir,
        embedding_function=get_embeddings(),
        collection_name=COLLECTION_NAME,
        client=client,
    )

    llm = ChatGroq(
        model=model_name,
        groq_api_key=groq_api_key,
        temperature=0,
        max_tokens=1024,
        max_retries=5,
    )

    # 1. Base Retriever: Top-10 candidates from ChromaDB
    base_retriever = vectordb.as_retriever(search_kwargs={"k": 10})

    # 2. MultiQueryRetriever (Query Division): Generates sub-queries
    mq_retriever = MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm
    )

    # 3. Contextual Compression: Extracts relevant snippets from retrieved chunks
    compressor = LLMChainExtractor.from_llm(llm)
    compressed_retriever = ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=mq_retriever
    )

    # 4. Enrich retriever to guarantee source_file and page exist for document_prompt
    final_retriever = CitationMetadataEnricher(base_retriever=compressed_retriever)

    # 5. Formatter that injects source_file and page into context
    document_prompt = PromptTemplate(
        input_variables=["page_content", "source_file", "page"],
        template="[Document: {source_file} | Page: {page}]\n{page_content}"
    )

    # 6. Strict QA prompt enforcing factual grounding and inline citations
    CUSTOM_PROMPT_TEMPLATE = """You are a highly efficient legal assistant. Use ONLY the context below to answer the question.
If the context does not contain the answer, reply: "Not found in the documents."
Every factual claim must be directly supported by the context. Cite the source inline by referencing the source_file and page number in square brackets right after the relevant sentence (example: [contract.pdf, page 2]).
Format the response in a clear and structured way with headings and bullet points.

---------------------
Context:
{context}
---------------------
Question:
{question}

Answer (grounded strictly in the context above, with inline [source_file, page X] citations):"""

    CUSTOM_PROMPT = PromptTemplate(
        template=CUSTOM_PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=final_retriever,
        return_source_documents=True,
        chain_type_kwargs={
            "prompt": CUSTOM_PROMPT,
            "document_prompt": document_prompt,
            "document_variable_name": "context"
        },
    )
    return qa


def answer_query(query: str, qa=None):
    if qa is None:
        qa = get_retrieval_qa()
    result = qa.invoke({"query": query})

    answer_text = result.get("result", "").strip()
    source_docs = result.get("source_documents", [])

    # Extract unique source files and pages retrieved
    seen = set()
    sources_summary = []
    for doc in source_docs:
        src = doc.metadata.get("source_file", doc.metadata.get("source", "Unknown Document"))
        pg = doc.metadata.get("page", 1)
        key = (src, pg)
        if key not in seen:
            seen.add(key)
            sources_summary.append({"source": src, "page": pg})

    return {
        "result": answer_text,
        "sources": sources_summary,
        "source_documents": source_docs
    }
