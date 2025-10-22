from abc import ABC, abstractmethod
from typing import Dict, List, Optional
from src.llm.base import BaseLLM
from src.utils.config.config import TeachingConfig

class ITeachingStrategy(ABC):
    """Interface for teaching strategies."""
    
    @abstractmethod
    def update_teaching_level(self, level_json: Dict) -> None:
        """Update the teaching level and score."""
        pass
    
    @abstractmethod
    def improve_level(self, level_json: Dict) -> Dict:
        """Improve the current learning level."""
        pass
    
    @abstractmethod
    def update_level(self, updated_level_dict: Dict, current_level_dict: Dict) -> Dict:
        """Update the learning level based on current and updated levels."""
        pass

class IQuestionGenerator(ABC):
    """Interface for question generation."""
    
    @abstractmethod
    def generate_task(
        self,
        level: str,
        score: float,
        sub_objectives: Dict,
        task: Optional[str] = None,
        question_type: str = "normal"
    ) -> str:
        """Generate a task based on the given parameters."""
        pass
    
    @abstractmethod
    def generate_question(
        self,
        sub_objectives: Dict,
        level: str,
        score: float,
        task: str,
        question_type: str = "normal"
    ) -> str:
        """Generate a question based on the given parameters."""
        pass

class ILevelEvaluator(ABC):
    """Interface for level evaluation."""
    
    @abstractmethod
    def evaluate_level(
        self,
        sub_objectives: Dict,
        question: str,
        student_answer: str,
        improved_level: str,
        improved_score: float,
        previous_level: str,
        previous_score: float,
        question_type: str = "normal"
    ) -> Dict:
        """Evaluate the student's level based on their answer."""
        pass
    
    @abstractmethod
    def evaluate_task(
        self,
        sub_objectives: Dict,
        question: str,
        student_answer: str,
        improved_level: str,
        improved_score: float,
        previous_level: str,
        previous_score: float,
        task: Optional[str] = None,
        question_type: str = "normal"
    ) -> Dict:
        """Evaluate the student's task completion."""
        pass 