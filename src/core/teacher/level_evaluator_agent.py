from typing import Dict, Optional
from langchain_core.prompts import PromptTemplate
from src.core.teacher.base_agent import BaseAgent, AgentConfig
from src.utils.prompt.templates import (
    EVAL_LEVEL_PROMPT,
    EVAL_LEVEL_MATH_PROMPT,
    EVAL_LEVEL_CODE_PROMPT,
    EVAL_TASK_PROMPT,
    EVAL_TASK_MATH_PROMPT,
    EVAL_TASK_CODE_PROMPT
)
from src.utils.prompt.templates.personalized_prompts import (
    PERSONALIZED_EVALUATION_PROMPT
)
from src.utils.config.constants import LEARNING_LEVELS

class LevelEvaluatorAgent(BaseAgent):
    """Agent responsible for evaluating student's learning level"""
    
    def __init__(self, llm, config: AgentConfig):
        super().__init__(llm, config)
        self.level_mapping = {
            "beginner": "memory",
            "intermediate": "comprehension",
            "advanced": "application",
            "expert": "analysis",
            "master": "evaluation",
            "guru": "creation"
        }
        self.prompt_templates = {
            "normal": {
                "level": EVAL_LEVEL_PROMPT,
                "task": EVAL_TASK_PROMPT
            },
            "mathdial": {
                "level": EVAL_LEVEL_MATH_PROMPT,
                "task": EVAL_TASK_MATH_PROMPT
            },
            "human_eval": {
                "level": EVAL_LEVEL_CODE_PROMPT,
                "task": EVAL_TASK_CODE_PROMPT
            }
        }
    
    def evaluate_level(
        self,
        sub_objectives: Dict,
        question: str,
        student_answer: str,
        improved_level: str,
        improved_score: float,
        previous_level: str,
        previous_score: float,
        question_type: str = "normal",
        student_profile: Optional[Dict] = None
    ) -> Dict:
        """
        Evaluate the student's level based on their answer
        
        Args:
            sub_objectives: Dictionary of learning objectives
            question: The question asked
            student_answer: Student's answer
            improved_level: Improved level
            improved_score: Improved score
            previous_level: Previous level
            previous_score: Previous score
            question_type: Type of question
            student_profile: Optional dictionary containing student preferences
            
        Returns:
            Dictionary containing evaluation results
        """
        try:
            if student_profile:
                # Use personalized evaluation template
                template = PERSONALIZED_EVALUATION_PROMPT
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "topic",
                        "level",
                        "score",
                        "teaching_style",
                        "question_frequency",
                        "interaction_mode",
                        "question",
                        "answer"
                    ]
                )
                
                evaluation = self.llm.generate(
                    prompt.format(
                        topic=sub_objectives.get("topic", "Python programming"),
                        level=previous_level,
                        score=previous_score,
                        teaching_style=student_profile.get("teaching_style", "medium"),
                        question_frequency=student_profile.get("question_frequency", "medium"),
                        interaction_mode=student_profile.get("interaction_mode", "interactive"),
                        question=question,
                        answer=student_answer
                    )
                )
            else:
                # Use standard evaluation template
                template = self.prompt_templates.get(
                    question_type, 
                    self.prompt_templates["normal"]
                )["level"]
                
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "objectives",
                        "current_level",
                        "current_score",
                        "question",
                        "answer"
                    ]
                )
                
                evaluation = self.llm.generate(
                    prompt.format(
                        objectives=sub_objectives,
                        current_level=previous_level,
                        current_score=previous_score,
                        question=question,
                        answer=student_answer
                    )
                )
            
            return self._parse_evaluation(evaluation)
        except Exception as e:
            return self._handle_error(e)
    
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
        question_type: str = "normal",
        student_profile: Optional[Dict] = None
    ) -> Dict:
        """
        Evaluate the student's task completion
        
        Args:
            sub_objectives: Dictionary of learning objectives
            question: The question asked
            student_answer: Student's answer
            improved_level: Improved level
            improved_score: Improved score
            previous_level: Previous level
            previous_score: Previous score
            task: Optional specific task
            question_type: Type of question
            student_profile: Optional dictionary containing student preferences
            
        Returns:
            Dictionary containing evaluation results
        """
        try:
            if student_profile:
                # Use personalized evaluation template
                template = PERSONALIZED_EVALUATION_PROMPT
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "topic",
                        "level",
                        "score",
                        "teaching_style",
                        "question_frequency",
                        "interaction_mode",
                        "question",
                        "answer"
                    ]
                )
                
                evaluation = self.llm.generate(
                    prompt.format(
                        topic=sub_objectives.get("topic", "Python programming"),
                        level=previous_level,
                        score=previous_score,
                        teaching_style=student_profile.get("teaching_style", "medium"),
                        question_frequency=student_profile.get("question_frequency", "medium"),
                        interaction_mode=student_profile.get("interaction_mode", "interactive"),
                        question=task or question,
                        answer=student_answer
                    )
                )
            else:
                # Use standard evaluation template
                template = self.prompt_templates.get(
                    question_type, 
                    self.prompt_templates["normal"]
                )["task"]
                
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "objectives",
                        "current_level",
                        "current_score",
                        "task",
                        "solution"
                    ]
                )
                
                evaluation = self.llm.generate(
                    prompt.format(
                        objectives=sub_objectives,
                        current_level=previous_level,
                        current_score=previous_score,
                        task=task or question,
                        solution=student_answer
                    )
                )
            
            return self._parse_evaluation(evaluation)
        except Exception as e:
            return self._handle_error(e)
    
    def _parse_evaluation(self, evaluation: str) -> Dict:
        """
        Parse the evaluation response into a dictionary
        
        Args:
            evaluation: Evaluation response string
            
        Returns:
            Dictionary containing parsed evaluation results
        """
        try:
            import json
            import re
            
            # Clean the evaluation string
            evaluation = evaluation.strip()
            
            # Try multiple parsing strategies
            result = None
            
            # Strategy 1: Look for JSON object in the response
            json_patterns = [
                r'\{[^{}]*"level"[^{}]*\}',  # Simple JSON object
                r'\{.*?"level".*?\}',        # More flexible JSON
                r'\{.*?\}',                  # Any JSON-like object
            ]
            
            for pattern in json_patterns:
                json_match = re.search(pattern, evaluation, re.DOTALL)
                if json_match:
                    try:
                        result = json.loads(json_match.group(0))
                        break
                    except json.JSONDecodeError:
                        continue
            
            # Strategy 2: Try to parse the entire string as JSON
            if result is None:
                try:
                    result = json.loads(evaluation)
                except json.JSONDecodeError:
                    pass
            
            # Strategy 3: Try to extract key-value pairs manually
            if result is None:
                result = {}
                # Extract level
                level_match = re.search(r'"level"\s*:\s*"([^"]+)"', evaluation, re.IGNORECASE)
                if level_match:
                    result["level"] = level_match.group(1)
                
                # Extract score
                score_match = re.search(r'"score"\s*:\s*([0-9.]+)', evaluation, re.IGNORECASE)
                if score_match:
                    result["score"] = float(score_match.group(1))
                
                # Extract feedback/remark
                feedback_match = re.search(r'"(?:feedback|remark|remarks)"\s*:\s*"([^"]+)"', evaluation, re.IGNORECASE)
                if feedback_match:
                    result["feedback"] = feedback_match.group(1)
            
            # If still no result, create default
            if not result:
                result = {}
            
            level = result.get("level", "memory").lower()
            
            if level in self.level_mapping:
                level = self.level_mapping[level]
            elif level not in LEARNING_LEVELS:
                level = "memory"
            
            # Try multiple possible feedback fields
            feedback_fields = ["feedback", "remarks", "remark", "comment", "evaluation", "assessment"]
            feedback = "No feedback provided"
            
            for field in feedback_fields:
                if field in result and result[field]:
                    feedback = str(result[field])
                    break
            
            # If no feedback found, try to extract from original text
            if feedback == "No feedback provided":
                # Try to extract feedback from original evaluation text
                import re
                feedback_patterns = [
                    r'"(?:feedback|remarks|remark|comment|evaluation|assessment)"\s*:\s*"([^"]+)"',
                    r'(?:feedback|remarks|remark|comment|evaluation|assessment)[:\s]+([^"]+)',
                    r'feedback[:\s]+([^"]+)',
                    r'evaluation[:\s]+([^"]+)'
                ]
                
                for pattern in feedback_patterns:
                    match = re.search(pattern, evaluation, re.IGNORECASE)
                    if match:
                        feedback = match.group(1).strip()
                        break
            
            return {
                "level": level,
                "score": float(result.get("score", result.get("new_score", 0.2))),
                "remark": feedback
            }
        except Exception as e:
            # Return default values instead of error
            return {
                "level": "memory",
                "score": 0.2,
                "remark": f"Evaluation parsing failed: {str(e)}"
            } 