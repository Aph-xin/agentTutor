from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class IKnowledgeRetriever(ABC):
    """Knowledge retriever interface"""
    
    @abstractmethod
    def get_retriever(self) -> Any:
        """Create retrieval tool"""
        pass
    
    @abstractmethod
    def archive_knowledge(self, directory: str) -> None:
        """Archive knowledge base"""
        pass
    
    @abstractmethod
    def load_archived_vectorstore(self, directory: str) -> None:
        """Load archived vector store data"""
        pass
    
    @abstractmethod
    def search(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Search knowledge base"""
        pass

class IResponseGenerator(ABC):
    """Response generator interface"""
    
    @abstractmethod
    def answer_directly(self, question: str) -> str:
        """Answer question directly"""
        pass
    
    @abstractmethod
    def grade_knowledge(self, state: Dict[str, Any]) -> str:
        """Evaluate knowledge relevance"""
        pass
    
    @abstractmethod
    def brain_agent(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Process student brain state"""
        pass

class IStateManager(ABC):
    """State manager interface"""
    
    @abstractmethod
    def update_student_level(self, level_json: Dict[str, Any]) -> None:
        """Update student level"""
        pass
    
    @abstractmethod
    def create_workflow(self) -> Dict[str, Any]:
        """Create workflow"""
        pass 