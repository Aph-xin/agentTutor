from typing import Dict, List
from dataclasses import dataclass
from datetime import datetime

@dataclass
class LevelChange:
    timestamp: datetime
    old_level: str
    new_level: str
    reason: str

@dataclass
class ScoreChange:
    timestamp: datetime
    old_score: float
    new_score: float
    reason: str

class IStudentProfile:
    """Interface defining the student profile behavior"""
    
    @property
    def level(self) -> str:
        """Get current level"""
        pass
    
    @property
    def score(self) -> float:
        """Get current score"""
        pass
    
    @property
    def teaching_style(self) -> str:
        """Get preferred teaching style (e.g. 'concise', 'detailed')"""
        pass
    
    @property
    def question_frequency(self) -> str:
        """Get preferred question frequency (e.g. 'high', 'medium', 'low')"""
        pass
    
    @property
    def interaction_mode(self) -> str:
        """Get preferred interaction mode (e.g. 'report', 'interactive')"""
        pass
    
    @property
    def level_history(self) -> List[LevelChange]:
        """Get level change history"""
        pass
    
    @property
    def score_history(self) -> List[ScoreChange]:
        """Get score change history"""
        pass
    
    def update_level(self, new_level: str, reason: str = "") -> None:
        """Update student level"""
        pass
    
    def update_score(self, new_score: float, reason: str = "") -> None:
        """Update student score"""
        pass
    
    def to_dict(self) -> Dict:
        """Convert profile to dictionary"""
        pass
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'IStudentProfile':
        """Create profile from dictionary"""
        pass 