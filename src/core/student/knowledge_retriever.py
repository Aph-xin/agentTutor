from typing import List, Optional
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from langchain.tools.retriever import create_retriever_tool
from src.interfaces.student import IKnowledgeRetriever
from src.utils.config.config import VectorStoreConfig

class KnowledgeRetriever(IKnowledgeRetriever):
    """Implementation of knowledge retrieval."""
    
    def __init__(
        self,
        persist_directory: str,
        collection_name: str,
        embedding_model: Optional[OpenAIEmbeddings] = None
    ):
        self.embedding_model = embedding_model or OpenAIEmbeddings()
        self.vectorstore = Chroma(
            persist_directory=persist_directory,
            collection_name=collection_name,
            embedding_function=self.embedding_model
        )
        self.retriever = self.vectorstore.as_retriever()
        self.retriever_tool = None
        self.tools = []
    
    def get_retriever(self) -> None:
        """Create a retriever tool using the knowledge base."""
        self.retriever_tool = create_retriever_tool(
            self.retriever,
            "retrieve_knowledge_base",
            "Search and return information in my brain."
        )
        self.tools.append(self.retriever_tool)
    
    def archive_knowledge(self, archive_dir: str) -> None:
        """Archive the student's knowledge base."""
        self.persist()
    
    def load_archived_vectorstore(self, archive_dir: str) -> None:
        """Load archived vectorstore data."""
        self.vectorstore = Chroma(
            persist_directory=archive_dir,
            embedding_function=self.embedding_model
        )
        self.get_retriever()
    
    def search(self, query: str, k: int = 4) -> List[Document]:
        """Search for relevant documents."""
        return self.retriever.invoke(query, k=k)
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store."""
        self.vectorstore.add_documents(documents)
    
    def persist(self) -> None:
        """Persist the vector store."""
        # ChromaDB automatically persists data when using persist_directory
        # No manual persist() call needed in newer versions
        pass 