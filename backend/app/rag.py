
import os, io
from typing import List, Tuple
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
DEFAULT_CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))
PERSIST_DIR = os.getenv("PERSIST_DIR", "/data/chroma")

class RagEngine:
    def __init__(self):
        os.makedirs(PERSIST_DIR, exist_ok=True)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", " ", ""]
        )
        self.prompt = PromptTemplate.from_template(
            """You are a helpful software assistant. Answer the question using ONLY the provided context.
If the answer is not in the context, say you don't know.
Be concise and factual.

Question: {question}

Context:
{context}

Answer:"""
        )

    def _embeddings(self, provider: str):
        provider = provider or "openai"
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is not set; set it or use provider='local'.")
            return OpenAIEmbeddings(model=DEFAULT_EMBEDDING_MODEL)
        elif provider == "local":
            model_name = os.getenv("HF_EMBEDDINGS_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
            return HuggingFaceEmbeddings(model_name=model_name)
        else:
            raise ValueError(f"Unknown embeddings provider: {provider}")

    def _llm(self, provider: str):
        if provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY is not set; set it or use provider='local'.")
            return ChatOpenAI(model=DEFAULT_CHAT_MODEL, temperature=0)
        elif provider == "local":
            return None
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")

    def _vs(self, namespace: str, provider: str) -> Chroma:
        embeddings = self._embeddings(provider)
        return Chroma(
            collection_name=namespace,
            embedding_function=embeddings,
            persist_directory=PERSIST_DIR,
        )

    def _split(self, texts: List[str]) -> List[Document]:
        docs = [Document(page_content=t) for t in texts if t and t.strip()]
        if not docs:
            return []
        return self.splitter.split_documents(docs)

    def ingest_texts(self, namespace: str, texts: List[str], provider: str = "openai") -> int:
        chunks = self._split(texts)
        if not chunks:
            return 0
        vs = self._vs(namespace, provider)
        vs.add_documents(chunks)
        vs.persist()
        return len(chunks)

    def ingest_file(self, namespace: str, file_bytes: bytes, filename: str, provider: str = "openai") -> int:
        if not file_bytes:
            raise ValueError("Empty file.")
        name = (filename or "").lower()
        if name.endswith(".pdf"):
            pdf = PdfReader(io.BytesIO(file_bytes))
            pages = [p.extract_text() or "" for p in pdf.pages]
            texts = pages
        elif name.endswith(".txt") or not name:
            texts = [file_bytes.decode("utf-8", errors="ignore")]
        else:
            raise ValueError("Unsupported file type; only PDF and TXT are allowed for Day 3.")
        return self.ingest_texts(namespace=namespace, texts=texts, provider=provider)

    def answer(self, question: str, namespace: str, top_k: int = 4, provider: str = "openai") -> Tuple[str, List[str]]:
        vs = self._vs(namespace, provider)
        try:
            docs = vs.similarity_search(question, k=max(1, top_k))
        except Exception:
            docs = []
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        llm = self._llm(provider)
        if llm is None:
            best = docs[0].page_content if docs else "No relevant context found."
            return best, [d.page_content[:280] for d in docs]
        try:
            chain = self.prompt | llm | StrOutputParser()
            answer = chain.invoke({"question": question, "context": context})
            return answer, [d.page_content[:280] for d in docs]
        except Exception:
            best = docs[0].page_content if docs else "No relevant context found."
            return best, [d.page_content[:280] for d in docs]

    def count(self, namespace: str, provider: str = "openai") -> int:
        vs = self._vs(namespace, provider)
        try:
            return vs._collection.count()
        except Exception:
            return 0
