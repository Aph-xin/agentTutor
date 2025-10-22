from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class IKnowledgeRetriever(ABC):
    """知识检索器接口"""
    
    @abstractmethod
    def get_retriever(self) -> Any:
        """创建检索工具"""
        pass
    
    @abstractmethod
    def archive_knowledge(self, directory: str) -> None:
        """归档知识库"""
        pass
    
    @abstractmethod
    def load_archived_vectorstore(self, directory: str) -> None:
        """加载已归档的向量存储数据"""
        pass
    
    @abstractmethod
    def search(self, query: str, k: Optional[int] = None) -> List[Dict[str, Any]]:
        """搜索知识库"""
        pass

class IResponseGenerator(ABC):
    """响应生成器接口"""
    
    @abstractmethod
    def answer_directly(self, question: str) -> str:
        """直接回答问题"""
        pass
    
    @abstractmethod
    def grade_knowledge(self, state: Dict[str, Any]) -> str:
        """评估知识相关性"""
        pass
    
    @abstractmethod
    def brain_agent(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """处理学生大脑状态"""
        pass

class IStateManager(ABC):
    """状态管理器接口"""
    
    @abstractmethod
    def update_student_level(self, level_json: Dict[str, Any]) -> None:
        """更新学生水平"""
        pass
    
    @abstractmethod
    def create_workflow(self) -> Dict[str, Any]:
        """创建工作流"""
        pass 