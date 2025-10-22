from typing import Dict, List, Optional
from datetime import datetime
from src.interfaces.student_profile import IStudentProfile, LevelChange, ScoreChange

class StudentProfile(IStudentProfile):
    """Implementation of student profile"""
    
    def __init__(
        self,
        initial_level: str = "beginner",
        initial_score: float = 0.0,
        name: str = "",
        teaching_style: str = "medium",
        question_frequency: str = "medium",
        interaction_mode: str = "interactive",
        additional_info: Optional[Dict] = None
    ):
        self._level = initial_level
        self._score = initial_score
        self._name = name
        self._teaching_style = teaching_style
        self._question_frequency = question_frequency
        self._interaction_mode = interaction_mode
        self._additional_info = additional_info or {}
        self._level_history: List[LevelChange] = []
        self._score_history: List[ScoreChange] = []
        
        # Record initial state
        self._record_level_change(initial_level, "Initial level")
        self._record_score_change(initial_score, "Initial score")
    
    @property
    def level(self) -> str:
        return self._level
    
    @property
    def score(self) -> float:
        return self._score
    
    @property
    def teaching_style(self) -> str:
        return self._teaching_style
    
    @property
    def question_frequency(self) -> str:
        return self._question_frequency
    
    @property
    def interaction_mode(self) -> str:
        return self._interaction_mode
    
    @property
    def level_history(self) -> List[LevelChange]:
        return self._level_history.copy()
    
    @property
    def score_history(self) -> List[ScoreChange]:
        return self._score_history.copy()
    
    def _record_level_change(self, new_level: str, reason: str) -> None:
        change = LevelChange(
            timestamp=datetime.now(),
            old_level=self._level,
            new_level=new_level,
            reason=reason
        )
        self._level_history.append(change)
    
    def _record_score_change(self, new_score: float, reason: str) -> None:
        change = ScoreChange(
            timestamp=datetime.now(),
            old_score=self._score,
            new_score=new_score,
            reason=reason
        )
        self._score_history.append(change)
    
    def update_level(self, new_level: str, reason: str = "") -> None:
        if new_level != self._level:
            self._record_level_change(new_level, reason)
            self._level = new_level
    
    def update_score(self, new_score: float, reason: str = "") -> None:
        if new_score != self._score:
            self._record_score_change(new_score, reason)
            self._score = new_score
    
    def update_preferences(self, teaching_style: str, question_frequency: str, interaction_mode: str) -> None:
        """Update student's learning preferences"""
        self._teaching_style = teaching_style
        self._question_frequency = question_frequency
        self._interaction_mode = interaction_mode
    
    def to_dict(self) -> Dict:
        return {
            "level": self._level,
            "score": self._score,
            "name": self._name,
            "teaching_style": self._teaching_style,
            "question_frequency": self._question_frequency,
            "interaction_mode": self._interaction_mode,
            "additional_info": self._additional_info,
            "level_history": [
                {
                    "timestamp": change.timestamp.isoformat(),
                    "old_level": change.old_level,
                    "new_level": change.new_level,
                    "reason": change.reason
                }
                for change in self._level_history
            ],
            "score_history": [
                {
                    "timestamp": change.timestamp.isoformat(),
                    "old_score": change.old_score,
                    "new_score": change.new_score,
                    "reason": change.reason
                }
                for change in self._score_history
            ]
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'StudentProfile':
        profile = cls(
            initial_level=data.get("level", "beginner"),
            initial_score=data.get("score", 0.0),
            name=data.get("name", ""),
            teaching_style=data.get("teaching_style", "medium"),
            question_frequency=data.get("question_frequency", "medium"),
            interaction_mode=data.get("interaction_mode", "interactive"),
            additional_info=data.get("additional_info", {})
        )
        
        # Clear initial history
        profile._level_history.clear()
        profile._score_history.clear()
        
        # Restore history
        for level_change in data.get("level_history", []):
            profile._level_history.append(LevelChange(
                timestamp=datetime.fromisoformat(level_change["timestamp"]),
                old_level=level_change["old_level"],
                new_level=level_change["new_level"],
                reason=level_change["reason"]
            ))
            
        for score_change in data.get("score_history", []):
            profile._score_history.append(ScoreChange(
                timestamp=datetime.fromisoformat(score_change["timestamp"]),
                old_score=score_change["old_score"],
                new_score=score_change["new_score"],
                reason=score_change["reason"]
            ))
        
        return profile 