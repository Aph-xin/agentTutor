from typing import Dict, Optional, List
from src.llm.base import BaseLLM
from src.llm.openai import OpenAILLM
from src.llm.vllm import VLLMClient
from src.core.teacher.base_agent import AgentConfig
from src.core.teacher.teaching_strategy_agent import TeachingStrategyAgent
from src.core.teacher.question_generator_agent import QuestionGeneratorAgent
from src.core.teacher.level_evaluator_agent import LevelEvaluatorAgent
from src.core.teacher.taxonomy_solver_agent import TaxonomySolverAgent
from src.core.teacher.dialogue_agent import DialogueAgent
from src.core.teacher.multimodal_agent import MultimodalAgent
from src.utils.config.config import TeachingConfig
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.core.knowledge.enhanced_knowledge_base import EnhancedKnowledgeBase
from src.llm.multimodal import MultimodalClient
# TreeSearch module has been removed, using TeachingStrategyAgent instead
from langchain_core.messages import HumanMessage
import os
import logging

logger = logging.getLogger(__name__)

class Teacher:
    """Main Teacher class that combines all teaching agents."""
    
    def __init__(
        self,
        config: Dict,
        teaching_config: Optional[TeachingConfig] = None,
        knowledge_base: Optional[KnowledgeBase] = None
    ):
        """
        Initialize the Teacher with multiple agents
        
        Args:
            config: Dictionary containing configuration for all agents
            teaching_config: Optional teaching configuration
            knowledge_base: Optional knowledge base for RAG functionality
        """
        self.config = teaching_config or TeachingConfig()
        self.agents = {}
        self.knowledge_base = knowledge_base
        self.dialogue_agent = None
        self.multimodal_agent = None
        self.init_agents(config)
        
        # Initialize state
        self.sub_goals = {}
    
    def init_agents(self, config: Dict):
        """Initialize all teaching agents with their specific configurations"""
        try:
            # Initialize TeachingStrategyAgent
            strategy_config = AgentConfig(
                model=config.get("teaching_strategy", {}).get("model", "gpt-3.5-turbo"),
                api_key=config.get("teaching_strategy", {}).get("api_key"),
                base_url=config.get("teaching_strategy", {}).get("base_url")
            )
            self.agents["teaching_strategy"] = TeachingStrategyAgent(
                llm=OpenAILLM(
                    api_key=strategy_config.api_key,
                    base_url=strategy_config.base_url,
                    model=strategy_config.model
                ),
                config=strategy_config
            )
            
            # Initialize QuestionGeneratorAgent
            generator_config = AgentConfig(
                model=config.get("question_generator", {}).get("model", "gpt-3.5-turbo"),
                api_key=config.get("question_generator", {}).get("api_key"),
                base_url=config.get("question_generator", {}).get("base_url")
            )
            self.agents["question_generator"] = QuestionGeneratorAgent(
                llm=OpenAILLM(
                    api_key=generator_config.api_key,
                    base_url=generator_config.base_url,
                    model=generator_config.model
                ),
                config=generator_config
            )
            
            # Initialize LevelEvaluatorAgent
            evaluator_config = AgentConfig(
                model=config.get("level_evaluator", {}).get("model", "gpt-3.5-turbo"),
                api_key=config.get("level_evaluator", {}).get("api_key"),
                base_url=config.get("level_evaluator", {}).get("base_url")
            )
            self.agents["level_evaluator"] = LevelEvaluatorAgent(
                llm=OpenAILLM(
                    api_key=evaluator_config.api_key,
                    base_url=evaluator_config.base_url,
                    model=evaluator_config.model
                ),
                config=evaluator_config
            )
            
            # Initialize TaxonomySolverAgent
            solver_config = AgentConfig(
                model=config.get("taxonomy_solver", {}).get("model", "gpt-3.5-turbo"),
                api_key=config.get("taxonomy_solver", {}).get("api_key"),
                base_url=config.get("taxonomy_solver", {}).get("base_url")
            )
            self.agents["taxonomy_solver"] = TaxonomySolverAgent(
                llm=OpenAILLM(
                    api_key=solver_config.api_key,
                    base_url=solver_config.base_url,
                    model=solver_config.model
                ),
                config=solver_config
            )
            
        except Exception as e:
            logger.error(f"Failed to initialize agents: {str(e)}")
            raise
    
    @property
    def teaching_level(self) -> str:
        """Get the current teaching level."""
        return self.agents["teaching_strategy"].teaching_level
    
    @property
    def teaching_score(self) -> float:
        """Get the current teaching score."""
        return self.agents["teaching_strategy"].teaching_score
    
    def update_teaching_level(self, level_json: Dict) -> None:
        """Update the teaching level and score."""
        self.agents["teaching_strategy"].update_teaching_level(level_json)
    
    def generate_task(
        self,
        level: str,
        score: float,
        sub_objectives: Dict,
        task: Optional[str] = None,
        question_type: str = "normal",
        student_profile: Optional[Dict] = None
    ) -> str:
        """Generate a task based on the given parameters."""
        return self.agents["question_generator"].generate_task(
            level=level,
            score=score,
            sub_objectives=sub_objectives,
            task=task,
            question_type=question_type,
            student_profile=student_profile
        )
    
    def generate_question(
        self,
        sub_objectives: Dict,
        level: str,
        score: float,
        task: str,
        question_type: str = "normal",
        student_profile: Optional[Dict] = None
    ) -> str:
        """Generate a question based on the given parameters."""
        return self.agents["question_generator"].generate_question(
            sub_objectives=sub_objectives,
            level=level,
            score=score,
            task=task,
            question_type=question_type,
            student_profile=student_profile
        )
    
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
        """Evaluate the student's level based on their answer."""
        return self.agents["level_evaluator"].evaluate_level(
            sub_objectives=sub_objectives,
            question=question,
            student_answer=student_answer,
            improved_level=improved_level,
            improved_score=improved_score,
            previous_level=previous_level,
            previous_score=previous_score,
            question_type=question_type,
            student_profile=student_profile
        )
    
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
        """Evaluate the student's task completion."""
        return self.agents["level_evaluator"].evaluate_task(
            sub_objectives=sub_objectives,
            question=question,
            student_answer=student_answer,
            improved_level=improved_level,
            improved_score=improved_score,
            previous_level=previous_level,
            previous_score=previous_score,
            task=task,
            question_type=question_type,
            student_profile=student_profile
        )
    
    def improve_level(self, level_json: Dict) -> Dict:
        """Improve the current learning level."""
        return self.agents["teaching_strategy"].improve_level(level_json)
    
    def update_level(self, updated_level_dict: Dict, current_level_dict: Dict) -> Dict:
        """Update the learning level based on current and updated levels."""
        return self.agents["teaching_strategy"].update_level(updated_level_dict, current_level_dict)
    
    def tree_search(self, inputs: Dict) -> Dict:
        """Generate teaching content using MCTS tree search"""
        try:
            # Use TeachingStrategyAgent's search method instead of TreeSearch
            result = self.agents["teaching_strategy"].search(inputs)
            return {
                "summary": result.get("summary", "No teaching content generated"),
                "urls": result.get("urls", [])
            }
        except Exception as e:
            logger.error(f"MCTS search failed: {str(e)}")
            # Return basic response if MCTS search fails
            return {
                "summary": "Unable to generate detailed teaching content. Please try again.",
                "urls": []
            }
    
    def tree_search_implementation(self, inputs: Dict) -> Dict:
        """Generate teaching content using MCTS tree search implementation"""
        try:
            # Use TeachingStrategyAgent's search method instead of TreeSearch
            result = self.agents["teaching_strategy"].search(inputs)
            return {
                "summary": result.get("summary", "No teaching content generated"),
                "urls": result.get("urls", [])
            }
        except Exception as e:
            logger.error(f"MCTS search implementation failed: {str(e)}")
            return {
                "summary": "Unable to generate detailed teaching content. Please try again.",
                "urls": []
            }
            
    def teach(self, inputs: Dict) -> Dict:
        """Generate teaching content based on student's response and current level."""
        return self.tree_search_implementation(inputs)
    
    def first_question(self, topic: str) -> str:
        """Generate the first question about a topic."""
        return f"Do you know anything about the {topic}?"
    
    def first_question_he(self, topic: str, question: str) -> str:
        """Generate the first question for human evaluation."""
        return f"Do you know anything about how to write the code {topic}? The question and format is \n {question}."
    
    def first_question_mathdial(self, question: str) -> str:
        """Generate the first question for math dialogue."""
        return f"Can you solve the following math problem? {question}"
    
    def decompose(self, question: str) -> Dict:
        """
        Decompose a question into sub-goals using the taxonomy solver agent
        
        Args:
            question: The question to decompose
            
        Returns:
            Dictionary containing the decomposed sub-goals
        """
        try:
            print("\n" + "="*50)
            print(f"Student Input Question: {question}")
            print("="*50 + "\n")
            
            result = self.agents["taxonomy_solver"].decompose_problem(question, self.config.question_type)
            
            print("\n" + "-"*50)
            print("Teaching Objectives Decomposition:")
            print("-"*50)
            print(f"Topic: {result.get('topic', question)}")
            print("\nCognitive Levels:")
            for level in ["memory", "comprehension", "application", "analysis", "evaluation", "creation"]:
                objectives = result.get(level, [])
                print(f"\n{level.upper()}:")
                for i, obj in enumerate(objectives, 1):
                    print(f"  {i}. {obj}")
            print("-"*50 + "\n")
            
            self.sub_goals = result
            return result
        except Exception as e:
            print(f"\nError in decompose: {str(e)}")
            # Use default structure if error occurs
            self.sub_goals = {
                "topic": question,
                "memory": ["Basic concepts"],
                "comprehension": ["Understanding concepts"],
                "application": ["Applying concepts"],
                "analysis": ["Analyzing concepts"],
                "evaluation": ["Evaluating concepts"],
                "creation": ["Creating solutions"]
            }
            
            print("\n" + "-"*50)
            print("Default Teaching Objectives Decomposition:")
            print("-"*50)
            print(f"Topic: {question}")
            print("\nCognitive Levels:")
            for level in ["memory", "comprehension", "application", "analysis", "evaluation", "creation"]:
                objectives = self.sub_goals[level]
                print(f"\n{level.upper()}:")
                for i, obj in enumerate(objectives, 1):
                    print(f"  {i}. {obj}")
            print("-"*50 + "\n")
            
            return self.sub_goals
    
    def init_dialogue_agent(self, vllm_config: Dict) -> None:
        """Initialize dialogue agent"""
        try:
            # Create VLLM client
            vllm_client = VLLMClient(
                api_key=vllm_config.get("api_key", "dummy-key"),
                base_url=vllm_config.get("base_url", "http://localhost:8000/v1"),
                model=vllm_config.get("model", "llama-3.1-8b"),
                temperature=vllm_config.get("temperature", 0.7),
                max_tokens=vllm_config.get("max_tokens", 2048)
            )
            
            # Create dialogue agent
            dialogue_config = AgentConfig(
                model=vllm_config.get("model", "llama-3.1-8b"),
                api_key=vllm_config.get("api_key", "dummy-key"),
                base_url=vllm_config.get("base_url", "http://localhost:8000/v1")
            )
            
            self.dialogue_agent = DialogueAgent(
                llm=vllm_client,
                config=dialogue_config,
                knowledge_base=self.knowledge_base
            )
            
            logger.info("✅ Dialogue agent initialized successfully")
        except Exception as e:
            logger.error(f"❌ Dialogue agent initialization failed: {str(e)}")
            self.dialogue_agent = None
    
    def init_multimodal_agent(self, multimodal_config: Dict) -> None:
        """Initialize multimodal agent"""
        try:
            # Create multimodal client
            multimodal_client = MultimodalClient(
                api_key=multimodal_config.get("api_key", "dummy-key"),
                base_url=multimodal_config.get("base_url", "http://localhost:8000/v1"),
                model=multimodal_config.get("model", "Qwen/Qwen2.5-VL-7B-Instruct"),
                temperature=multimodal_config.get("temperature", 0.7),
                max_tokens=multimodal_config.get("max_tokens", 2048)
            )
            
            # Create multimodal agent config
            agent_config = AgentConfig(
                model=multimodal_config.get("model", "Qwen/Qwen2.5-VL-7B-Instruct"),
                api_key=multimodal_config.get("api_key", "dummy-key"),
                base_url=multimodal_config.get("base_url", "http://localhost:8000/v1")
            )
            
            # Create multimodal agent
            self.multimodal_agent = MultimodalAgent(
                llm=multimodal_client,
                config=agent_config,
                knowledge_base=self.knowledge_base
            )
            
            # Initialize multimodal processor
            self.multimodal_agent.init_multimodal_processor(multimodal_config)
            
            logger.info("✅ Multimodal agent initialized successfully")
        except Exception as e:
            logger.error(f"❌ Multimodal agent initialization failed: {str(e)}")
            self.multimodal_agent = None
    
    def start_interactive_teaching(
        self, 
        teaching_content: str, 
        topic: str,
        interaction_mode: str = "interactive"
    ) -> str:
        """Start interactive teaching"""
        if not self.dialogue_agent:
            logger.warning("⚠️ Dialogue agent not initialized, using passive mode")
            return self._passive_teaching(teaching_content)
        
        if interaction_mode == "interactive":
            return self._interactive_teaching(teaching_content, topic)
        elif interaction_mode == "mixed":
            return self._mixed_teaching(teaching_content, topic)
        else:
            return self._passive_teaching(teaching_content)
    
    def _interactive_teaching(self, teaching_content: str, topic: str) -> str:
        """Interactive teaching mode"""
        logger.info("🎯 Starting interactive teaching mode")
        
        # Start dialogue session
        self.dialogue_agent.start_dialogue_session(teaching_content, topic)
        
        # Return initial dialogue message
        return self.dialogue_agent.conversation_history[-1]["content"]
    
    def _mixed_teaching(self, teaching_content: str, topic: str) -> str:
        """Mixed teaching mode"""
        logger.info("🔄 Starting mixed teaching mode")
        
        # First show teaching content
        passive_content = self._passive_teaching(teaching_content)
        
        # Then start interactive dialogue
        if self.dialogue_agent:
            self.dialogue_agent.start_dialogue_session(teaching_content, topic)
            interactive_content = self.dialogue_agent.conversation_history[-1]["content"]
            
            # Combine content from both modes
            return f"{passive_content}\n\n--- Interactive Learning ---\n{interactive_content}"
        
        return passive_content
    
    def _passive_teaching(self, teaching_content: str) -> str:
        """Passive teaching mode (current mode)"""
        logger.info("📚 Using passive teaching mode")
        return teaching_content
    
    def process_student_response(
        self, 
        student_input: str, 
        use_rag: bool = True
    ) -> str:
        """Process student response (interactive mode)"""
        if not self.dialogue_agent:
            logger.warning("⚠️ Dialogue agent not initialized")
            return "Sorry, interactive features are not available."
        
        return self.dialogue_agent.process_student_input(student_input, use_rag)
    
    def generate_follow_up_question(self, topic: str) -> str:
        """Generate follow-up question"""
        if not self.dialogue_agent:
            return "Please continue learning related content."
        
        return self.dialogue_agent.generate_follow_up_question(topic)
    
    def assess_student_understanding(self, student_response: str) -> Dict:
        """Assess student understanding level"""
        if not self.dialogue_agent:
            return {
                "overall_score": 5,
                "feedback": "Unable to assess, interactive features not available",
                "suggestions": "Please use interactive mode for detailed assessment"
            }
        
        return self.dialogue_agent.assess_student_understanding(student_response)
    
    def end_interactive_session(self) -> Dict:
        """End interactive session"""
        if not self.dialogue_agent:
            return {"status": "no_session", "message": "No active interactive session"}
        
        return self.dialogue_agent.end_dialogue_session()
    
    def get_conversation_history(self) -> list:
        """Get conversation history"""
        if not self.dialogue_agent:
            return []
        
        return self.dialogue_agent.conversation_history
    
    # Multimodal agent methods
    def process_multimodal_knowledge(
        self, 
        file_path: str, 
        topic: str = "",
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict:
        """Process multimodal knowledge files"""
        if not self.multimodal_agent:
            logger.warning("⚠️ Multimodal agent not initialized")
            return {
                "success": False,
                "error": "Multimodal agent not initialized",
                "file_path": file_path
            }
        
        return self.multimodal_agent.process_multimodal_knowledge(
            file_path=file_path,
            topic=topic,
            generate_summary=generate_summary,
            add_to_knowledge_base=add_to_knowledge_base
        )
    
    def process_multimodal_directory(
        self, 
        directory_path: str,
        topic: str = "",
        recursive: bool = True,
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict:
        """Batch process multimodal knowledge directory"""
        if not self.multimodal_agent:
            logger.warning("⚠️ Multimodal agent not initialized")
            return {
                "success": False,
                "error": "Multimodal agent not initialized",
                "directory_path": directory_path
            }
        
        return self.multimodal_agent.process_multimodal_directory(
            directory_path=directory_path,
            topic=topic,
            recursive=recursive,
            generate_summary=generate_summary,
            add_to_knowledge_base=add_to_knowledge_base
        )
    
    def analyze_image_content(
        self, 
        image_path: str, 
        analysis_type: str = "general",
        topic: str = ""
    ) -> str:
        """Analyze image content"""
        if not self.multimodal_agent:
            logger.warning("⚠️ Multimodal agent not initialized")
            return "Multimodal agent not initialized"
        
        return self.multimodal_agent.analyze_image_content(
            image_path=image_path,
            analysis_type=analysis_type,
            topic=topic
        )
    
    def generate_teaching_content_from_multimodal(
        self, 
        text_content: str,
        image_paths: List[str] = None,
        topic: str = ""
    ) -> str:
        """Generate teaching content from multimodal content"""
        if not self.multimodal_agent:
            logger.warning("⚠️ Multimodal agent not initialized")
            return "Multimodal agent not initialized"
        
        return self.multimodal_agent.generate_teaching_content_from_multimodal(
            text_content=text_content,
            image_paths=image_paths,
            topic=topic
        )
    
    def get_multimodal_processing_statistics(self, results: List[Dict]) -> Dict:
        """Get multimodal processing statistics"""
        if not self.multimodal_agent:
            return {"error": "Multimodal agent not initialized"}
        
        return self.multimodal_agent.get_multimodal_processing_statistics(results)
    
    def generate_teaching_content_with_multimodal(
        self,
        question: str,
        level: str,
        score: float,
        sub_goals: Dict,
        answer: str,
        use_multimodal: bool = True
    ) -> Dict:
        """Generate teaching content with multimodal content"""
        if not self.multimodal_agent:
            logger.warning("⚠️ Multimodal agent not initialized")
            return {
                "summary": "Multimodal agent not initialized",
                "urls": [],
                "multimodal_content_used": False,
                "multimodal_content_count": 0
            }
        
        return self.multimodal_agent.generate_teaching_content_with_multimodal(
            question=question,
            level=level,
            score=score,
            sub_goals=sub_goals,
            answer=answer,
            use_multimodal=use_multimodal
        )
    
    def integrate_multimodal_knowledge_to_teaching(
        self,
        teaching_content: str,
        question: str,
        use_multimodal: bool = True
    ) -> str:
        """Integrate multimodal knowledge into teaching content"""
        if not self.multimodal_agent:
            return teaching_content
        
        return self.multimodal_agent.integrate_multimodal_knowledge_to_teaching(
            teaching_content=teaching_content,
            question=question,
            use_multimodal=use_multimodal
        )
    
    def analyze_image_with_modes(
        self,
        image_path: str,
        prompt: str = "Please describe the content of this image in detail",
        use_multimodal: bool = True
    ) -> str:
        """Analyze image using two modes"""
        if not self.multimodal_agent:
            return "Multimodal agent not initialized"
        
        return self.multimodal_agent.analyze_image_with_modes(
            image_path=image_path,
            prompt=prompt,
            use_multimodal=use_multimodal
        )
    
    def extract_text_with_modes(
        self,
        image_path: str,
        use_multimodal: bool = True
    ) -> str:
        """Extract text using two modes"""
        if not self.multimodal_agent:
            return "Multimodal agent not initialized"
        
        return self.multimodal_agent.extract_text_with_modes(
            image_path=image_path,
            use_multimodal=use_multimodal
        )
    
    def get_knowledge_base_statistics(self) -> Dict:
        """Get knowledge base statistics"""
        if not self.multimodal_agent:
            return {"error": "Multimodal agent not initialized"}
        
        return self.multimodal_agent.get_knowledge_base_statistics() 