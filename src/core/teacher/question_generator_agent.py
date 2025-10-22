from typing import Dict, Optional
from langchain_core.prompts import PromptTemplate
from src.core.teacher.base_agent import BaseAgent, AgentConfig
from src.utils.prompt.templates import (
    GEN_TASK_PROMPT,
    GEN_TASK_MATH_PROMPT,
    GEN_TASK_CODE_PROMPT,
    GEN_QUESTION_PROMPT,
    GEN_QUESTION_MATH_PROMPT,
    GEN_QUESTION_CODE_PROMPT
)
from src.utils.prompt.templates.personalized_prompts import (
    PERSONALIZED_TASK_PROMPT,
    PERSONALIZED_QUESTION_PROMPT
)

class QuestionGeneratorAgent(BaseAgent):
    """Agent responsible for generating questions and tasks"""
    
    def __init__(self, llm, config: AgentConfig):
        super().__init__(llm, config)
        self.prompt_templates = {
            "normal": {
                "task": GEN_TASK_PROMPT,
                "question": GEN_QUESTION_PROMPT
            },
            "mathdial": {
                "task": GEN_TASK_MATH_PROMPT,
                "question": GEN_QUESTION_MATH_PROMPT
            },
            "human_eval": {
                "task": GEN_TASK_CODE_PROMPT,
                "question": GEN_QUESTION_CODE_PROMPT
            }
        }
    
    def generate_task(
        self,
        level: str,
        score: float,
        sub_objectives: Dict,
        task: Optional[str] = None,
        question_type: str = "normal",
        student_profile: Optional[Dict] = None
    ) -> str:
        """
        Generate a task based on the given parameters
        
        Args:
            level: Current learning level
            score: Current learning score
            sub_objectives: Dictionary of learning objectives
            task: Optional specific task
            question_type: Type of question to generate
            student_profile: Optional dictionary containing student preferences
            
        Returns:
            Generated task string
        """
        try:
            if student_profile:
                # Use personalized task template
                template = PERSONALIZED_TASK_PROMPT
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "topic",
                        "memory",
                        "comprehension",
                        "application",
                        "analysis",
                        "evaluation",
                        "creation",
                        "level",
                        "score",
                        "teaching_style",
                        "question_frequency",
                        "interaction_mode",
                        "task"
                    ]
                )
                
                output = self.llm.generate(
                    prompt.format(
                        topic=sub_objectives['topic'],
                        memory=sub_objectives['memory'],
                        comprehension=sub_objectives['comprehension'],
                        application=sub_objectives['application'],
                        analysis=sub_objectives['analysis'],
                        evaluation=sub_objectives['evaluation'],
                        creation=sub_objectives['creation'],
                        level=level,
                        score=score,
                        teaching_style=student_profile.get("teaching_style", "medium"),
                        question_frequency=student_profile.get("question_frequency", "medium"),
                        interaction_mode=student_profile.get("interaction_mode", "interactive"),
                        task=task
                    )
                )
            else:
                # Use standard task template
                template = self.prompt_templates.get(
                    question_type, 
                    self.prompt_templates["normal"]
                )["task"]
                
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "topic",
                        "memory",
                        "comprehension",
                        "application",
                        "analysis",
                        "evaluation",
                        "creation",
                        "level",
                        "score",
                        "task",
                    ]
                )
                
                output = self.llm.generate(
                    prompt.format(
                        topic=sub_objectives['topic'],
                        memory=sub_objectives['memory'],
                        comprehension=sub_objectives['comprehension'],
                        application=sub_objectives['application'],
                        analysis=sub_objectives['analysis'],
                        evaluation=sub_objectives['evaluation'],
                        creation=sub_objectives['creation'],
                        level=level,
                        score=score,
                        task=task,
                    )
                )
            
            return output
        except Exception as e:
            return str(self._handle_error(e))
    
    def generate_question(
        self,
        sub_objectives: Dict,
        level: str,
        score: float,
        task: str,
        question_type: str = "normal",
        student_profile: Optional[Dict] = None
    ) -> str:
        """
        Generate a question based on the given parameters
        
        Args:
            sub_objectives: Dictionary of learning objectives
            level: Current learning level
            score: Current learning score
            task: Specific task
            question_type: Type of question to generate
            student_profile: Optional dictionary containing student preferences
            
        Returns:
            Generated question string
        """
        try:
            if student_profile:
                # Use personalized question template
                template = PERSONALIZED_QUESTION_PROMPT
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "topic",
                        "memory",
                        "comprehension",
                        "application",
                        "analysis",
                        "evaluation",
                        "creation",
                        "level",
                        "score",
                        "teaching_style",
                        "question_frequency",
                        "interaction_mode",
                        "task"
                    ]
                )
                
                next_question = self.llm.generate(
                    prompt.format(
                        topic=sub_objectives['topic'],
                        memory=sub_objectives['memory'],
                        comprehension=sub_objectives['comprehension'],
                        application=sub_objectives['application'],
                        analysis=sub_objectives['analysis'],
                        evaluation=sub_objectives['evaluation'],
                        creation=sub_objectives['creation'],
                        level=level,
                        score=score,
                        teaching_style=student_profile.get("teaching_style", "medium"),
                        question_frequency=student_profile.get("question_frequency", "medium"),
                        interaction_mode=student_profile.get("interaction_mode", "interactive"),
                        task=task
                    )
                )
            else:
                # Use standard question template
                template = self.prompt_templates.get(
                    question_type, 
                    self.prompt_templates["normal"]
                )["question"]
                
                prompt = PromptTemplate(
                    template=template,
                    input_variables=[
                        "topic",
                        "memory",
                        "comprehension",
                        "application",
                        "analysis",
                        "evaluation",
                        "creation",
                        "level",
                        "score",
                        "task"
                    ]
                )
                
                next_question = self.llm.generate(
                    prompt.format(
                        topic=sub_objectives['topic'],
                        memory=sub_objectives['memory'],
                        comprehension=sub_objectives['comprehension'],
                        application=sub_objectives['application'],
                        analysis=sub_objectives['analysis'],
                        evaluation=sub_objectives['evaluation'],
                        creation=sub_objectives['creation'],
                        level=level,
                        score=score,
                        task=task,
                    )
                )
            
            return next_question
        except Exception as e:
            return str(self._handle_error(e)) 
 
 