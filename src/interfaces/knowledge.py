from abc import ABC, abstractmethod
from typing import List, Optional
from langchain.schema import Document

class IKnowledgeBase(ABC):
    """Interface for knowledge base management."""
    
    @abstractmethod
    def load_documents(self) -> None:
        """Load documents from the knowledge base."""
        pass
    
    @abstractmethod
    def get_all_split(self) -> List[Document]:
        """Get all split documents."""
        pass
    
    @abstractmethod
    def get_documents(self) -> List[Document]:
        """Get all original documents."""
        pass
    
    @abstractmethod
    def save_documents(self, filepath: str) -> None:
        """Save documents to a file."""
        pass
    
    @abstractmethod
    def load_from_file(self, filepath: str) -> None:
        """Load documents from a file."""
        pass
    
    @abstractmethod
    def load_archived_documents(self, archive_dir: str) -> None:
        """Load archived documents."""
        pass 