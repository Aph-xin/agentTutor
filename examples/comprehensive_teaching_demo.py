import os
import sys
import json
import time
from pathlib import Path
import logging
from typing import Dict, Optional, List, Any
from dotenv import load_dotenv
from datetime import datetime

# Set project root directory
project_root = str(Path(__file__).parent.parent)
sys.path.insert(0, project_root)

from src.llm.openai import OpenAILLM
from src.core.teacher.teacher import Teacher
from src.core.student.student import Student
from src.core.student.student_profile import StudentProfile
from src.core.teacher.teaching_strategy_agent import TeachingStrategyAgent
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.core.knowledge.enhanced_knowledge_base import EnhancedKnowledgeBase
from src.utils.config.config import (
    LLMConfig,
    VectorStoreConfig,
    TeachingConfig
)
from src.utils.config.agent_config import load_agent_config
from src.core.teacher.base_agent import AgentConfig
from langchain_core.documents import Document
from src.llm.vllm import VLLMClient

# Create log directory
os.makedirs("./log", exist_ok=True)

# Configure logging
current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
log_file = f"./log/comprehensive_teaching_{current_time}.log"
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[
        logging.FileHandler(log_file, mode='w'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class ComprehensiveTeachingSession:
    """A comprehensive teaching session that integrates all features"""
    
    def __init__(
        self,
        teacher: Teacher,
        student: Student,
        teaching_strategy_agent: TeachingStrategyAgent,
        knowledge_base: KnowledgeBase,
        student_question: str,
        rounds: int = 3,
        question_type: str = "normal",
        gt_answer: Optional[str] = None,
        show_mcts_content: bool = True,
        show_knowledge_base: bool = True,
        teaching_style: str = "detailed",
        question_frequency: str = "high",
        interaction_mode: str = "passive",
        dialogue_turns: int = 3,
        teacher_knowledge_files: Optional[List[str]] = None,
        student_knowledge_files: Optional[List[str]] = None,
        enable_knowledge_retrieval: bool = True,
        enable_progress_tracking: bool = True
    ):
        self.teacher = teacher
        self.student = student
        self.teaching_strategy_agent = teaching_strategy_agent
        self.knowledge_base = knowledge_base
        self.student_question = student_question
        self.rounds = rounds
        self.question_type = question_type
        self.gt_answer = gt_answer
        self.start_time = None
        self.end_time = None
        self.show_mcts_content = show_mcts_content
        self.show_knowledge_base = show_knowledge_base
        self.enable_knowledge_retrieval = enable_knowledge_retrieval
        self.enable_progress_tracking = enable_progress_tracking
        self.dialogue_turns = max(0, int(dialogue_turns))
        
        # Knowledge files
        self.teacher_knowledge_files = teacher_knowledge_files or []
        self.student_knowledge_files = student_knowledge_files or []
        
        # Update student profile with preferences
        self.student.profile.update_preferences(
            teaching_style=teaching_style,
            question_frequency=question_frequency,
            interaction_mode=interaction_mode
        )
        
        # Initialize session data
        self.session_data = {
            "questions_asked": [],
            "answers_given": [],
            "evaluations": [],
            "teaching_content": [],
            "knowledge_retrieved": [],
            "progress_updates": [],
            "dialogue_sessions": [],
            "dialogue_turns": [],
            "interaction_mode": interaction_mode
        }
        
        # Log session configuration
        logger.info("\n" + "="*60)
        logger.info("🎓 TEACHING SESSION CONFIGURATION")
        logger.info("="*60)
        logger.info(f"Student Question: {student_question}")
        logger.info(f"Teaching Rounds: {rounds}")
        logger.info(f"Interaction Mode: {interaction_mode}")
        logger.info(f"Dialogue Turns: {self.dialogue_turns}")
        logger.info("="*60 + "\n")
    
    def initialize_session(self) -> None:
        """Initialize the comprehensive teaching session"""
        logger.info("🚀 INITIALIZING TEACHING SESSION")
        self.start_time = time.time()
        
        # Load teacher knowledge files if provided
        if self.teacher_knowledge_files:
            self._load_teacher_knowledge()
        
        # Load student knowledge files if provided
        if self.student_knowledge_files:
            self._load_student_knowledge()
        
        # Decompose teaching objectives
        logger.info("📚 Decomposing teaching objectives...")
        self.teacher.decompose(self.student_question)
        
        # Initialize knowledge base if enabled
        if self.enable_knowledge_retrieval:
            logger.info("🧠 Initializing knowledge base...")
            self._initialize_knowledge_base()
    
    def _load_teacher_knowledge(self) -> None:
        """Load teacher knowledge files for teaching strategy reference"""
        logger.info(f"📚 Loading {len(self.teacher_knowledge_files)} teacher knowledge files...")
        
        self.teacher_knowledge_content = []
        
        for file_path in self.teacher_knowledge_files:
            if os.path.exists(file_path):
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        self.teacher_knowledge_content.append({
                            'file_path': file_path,
                            'content': content,
                            'filename': os.path.basename(file_path)
                        })
                    logger.info(f"✅ Loaded teacher knowledge from: {file_path}")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to load teacher knowledge {file_path}: {str(e)}")
            else:
                logger.warning(f"⚠️ Teacher knowledge file not found: {file_path}")
    
    def _load_student_knowledge(self) -> None:
        """Load student knowledge files into the student's knowledge base"""
        logger.info(f"🧠 Loading {len(self.student_knowledge_files)} student knowledge files...")
        
        for file_path in self.student_knowledge_files:
            if os.path.exists(file_path):
                try:
                    # Create temporary knowledge base for student file
                    temp_kb = KnowledgeBase(
                        txt_file=file_path,
                        vector_store_config=VectorStoreConfig(
                            persist_directory="./data/student_chroma_db",
                            collection_name="student-brain"
                        )
                    )
                    temp_kb.load_documents()
                    
                    # Add documents to student's knowledge base
                    documents = temp_kb.get_documents()
                    for doc in documents:
                        self.knowledge_base.add_document(doc.page_content)
                    
                    logger.info(f"✅ Loaded student knowledge from: {file_path}")
                except Exception as e:
                    logger.warning(f"⚠️ Failed to load student knowledge {file_path}: {str(e)}")
            else:
                logger.warning(f"⚠️ Student knowledge file not found: {file_path}")
    
    def _initialize_knowledge_base(self) -> None:
        """Initialize and display knowledge base information"""
        try:
            # Load documents
            self.knowledge_base.load_documents()
            documents = self.knowledge_base.get_documents()
            logger.info(f"📚 Knowledge base loaded: {len(documents)} documents")
                
        except Exception as e:
            logger.warning(f"⚠️ Knowledge base initialization failed: {str(e)}")
    
    def generate_initial_question(self) -> str:
        """Generate the initial question based on question type and student preferences"""
        if self.question_type == "normal":
            question = self.teacher.first_question(topic=self.teacher.sub_goals["topic"])
        elif self.question_type == "human_eval":
            question = self.teacher.first_question_he(topic=self.teacher.sub_goals["topic"], question=self.student_question)
        elif self.question_type == "mathdial":
            question = self.teacher.first_question_mathdial(question=self.student_question)
        else:
            logger.error("Invalid question type. Using 'normal' type.")
            question = self.teacher.first_question(topic=self.teacher.sub_goals["topic"])
        
        return question
    
    def evaluate_student_answer(self, question: str, answer: str) -> Dict:
        """Evaluate student's answer with comprehensive feedback"""
        evaluated_level = self.teacher.evaluate_level(
            sub_objectives=self.teacher.sub_goals,
            student_answer=answer,
            question=question,
            improved_level=self.teacher.teaching_level,
            improved_score=self.teacher.teaching_score,
            previous_level=self.student.profile.level,
            previous_score=self.student.profile.score,
            question_type=self.question_type,
            student_profile=self.student.profile.to_dict()
        )
        
        # Handle error states
        if isinstance(evaluated_level, dict) and "status" in evaluated_level and evaluated_level["status"] == "error":
            evaluated_level = {
                "level": self.student.profile.level,
                "score": self.student.profile.score,
                "remark": "Unable to evaluate answer. Using previous level."
            }
        
        current_level = {"level": self.student.profile.level, "score": self.student.profile.score}
        updated_level = self.teacher.update_level(evaluated_level, current_level)
        
        # Track evaluation in session data
        self.session_data["evaluations"].append({
            "question": question,
            "answer": answer,
            "evaluation": evaluated_level,
            "updated_level": updated_level,
            "timestamp": time.time()
        })
        
        logger.info(f"✅ Evaluation completed [Level: {updated_level['level']}, Score: {updated_level['score']}]")
        return updated_level
    
    def conduct_teaching_with_mcts(self, question: str, answer: str, updated_level: Dict) -> Dict:
        """Conduct personalized teaching using MCTS Tree Search"""
        logger.info("🎯 CONDUCTING TEACHING WITH MCTS TREE SEARCH")
        
        # Update levels
        self.student.update_student_level(updated_level)
        self.teacher.update_teaching_level(self.teacher.improve_level(updated_level))
        
        # Update levels for teaching
        
        # Generate teaching content using MCTS with teacher knowledge reference
        teaching_inputs = {
            "question": question,
            "level": self.teacher.teaching_level,
            "level_score": self.teacher.teaching_score,
            "sub_goals": self.teacher.sub_goals,
            "gt_answer": self.gt_answer if self.gt_answer else "Not provided",
            "answer": answer,
            "student_profile": self.student.profile.to_dict(),
            "teacher_knowledge": self.teacher_knowledge_content if hasattr(self, 'teacher_knowledge_content') else []
        }
        
        # Use MCTS Tree Search to generate teaching content
        logger.info("🌳 Running MCTS Tree Search...")
        result = self.teaching_strategy_agent.search(teaching_inputs)
        
        # Integrate multimodal content if available
        if hasattr(self.teacher, 'integrate_multimodal_knowledge_to_teaching'):
            enhanced_content = self.teacher.integrate_multimodal_knowledge_to_teaching(
                teaching_content=result.get("summary", ""),
                question=question,
                use_multimodal=True
            )
            if enhanced_content != result.get("summary", ""):
                result["summary"] = enhanced_content
                result["multimodal_enhanced"] = True
                # logger.info("🖼️ Multimodal content integrated into teaching plan")
            else:
                result["multimodal_enhanced"] = False
        
        # Track teaching content
        self.session_data["teaching_content"].append({
            "question": question,
            "answer": answer,
            "mcts_result": result,
            "timestamp": time.time()
        })
        
        if self.show_mcts_content:
            logger.info("\n🌳 MCTS SEARCH RESULTS:")
            logger.info(f"Summary: {result['summary']}")
            logger.info(f"URLs: {result['urls']}")
            logger.info("-" * 50 + "\n")
        
        # Student learning with knowledge retrieval
        if self.enable_knowledge_retrieval:
            logger.info("🧠 Student learning with knowledge retrieval...")
            logger.info(f"📚 Storing teaching content in student's knowledge base...")
            logger.info(f"  • Content length: {len(result['summary'])} characters")
            logger.info(f"  • URLs: {len(result.get('urls', []))} sources")
            
            student_inputs = {
                "messages": [
                    ("user", result["summary"]),
                ],
                "mode": "learn",
                "urls": result["urls"],
            }
            self.student.brain_agent(student_inputs)
            
            logger.info("✅ Teaching content stored in student's knowledge base")
            
            # Track knowledge retrieval
            self.session_data["knowledge_retrieved"].append({
                "content": result["summary"],
                "urls": result["urls"],
                "timestamp": time.time()
            })
        else:
            logger.info("📚 Student learning without knowledge retrieval...")
            # Simple learning without knowledge base
            logger.info(f"Learning content: {result['summary']}")
        
        return result
    
    def conduct_interactive_teaching(self, question: str, answer: str, updated_level: Dict) -> Dict:
        """Conduct teaching using interactive teaching mode"""
        logger.info("🎯 Starting interactive teaching mode")
        
        # Update student and teacher levels
        self.student.update_student_level(updated_level)
        self.teacher.update_teaching_level(self.teacher.improve_level(updated_level))
        
        # Generate teaching content
        teaching_inputs = {
            "question": question,
            "level": self.teacher.teaching_level,
            "level_score": self.teacher.teaching_score,
            "sub_goals": self.teacher.sub_goals,
            "gt_answer": self.gt_answer if self.gt_answer else "Not provided",
            "answer": answer,
            "student_profile": self.student.profile.to_dict(),
            "teacher_knowledge": self.teacher_knowledge_content if hasattr(self, 'teacher_knowledge_content') else []
        }
        
        # Use MCTS to generate teaching strategy
        logger.info("🌳 Generating teaching strategy...")
        mcts_result = self.teaching_strategy_agent.search(teaching_inputs)
        
        # Use interactive teaching mode
        topic = self.teacher.sub_goals.get("topic", question)
        interactive_content = self.teacher.start_interactive_teaching(
            teaching_content=mcts_result["summary"],
            topic=topic,
            interaction_mode=self.student.profile.interaction_mode
        )
        
        # Record dialogue session
        dialogue_session = {
            "question": question,
            "answer": answer,
            "mcts_result": mcts_result,
            "interactive_content": interactive_content,
            "topic": topic,
            "timestamp": time.time()
        }
        self.session_data["dialogue_sessions"].append(dialogue_session)
        
        if self.show_mcts_content:
            logger.info("\n" + "="*80)
            logger.info("📚 MCTS GENERATED TEACHING CONTENT")
            logger.info("="*80)
            logger.info(mcts_result['summary'])
            logger.info("="*80 + "\n")
        
        # Multi-turn dialogue (Teacher ↔ Student)
        if self.dialogue_turns > 0:
            logger.info(f"\n🗣️ Starting Interactive Teaching Dialogue (Max {self.dialogue_turns} turns)")
            logger.info("="*60)
            
            # Use new dialogue system for multi-turn conversation
            if self.teacher.dialogue_agent:
                # Start student dialogue session
                self.student.start_dialogue_session(topic, interactive_content)
                
                # Write teaching strategy content to teacher context
                teaching_context = mcts_result["summary"]
                self.teacher.dialogue_agent.teaching_context = teaching_context
                self.teacher.dialogue_agent.current_topic = topic
                
                # Start teacher dialogue session with teaching strategy content
                self.teacher.dialogue_agent.start_dialogue_session(teaching_context, topic)
                
                # Use DialogueAgent for multi-turn dialogue
                dialogue_result = self.teacher.dialogue_agent.conduct_dialogue_with_student(
                    student=self.student,
                    max_turns=self.dialogue_turns,
                    use_rag=self.enable_knowledge_retrieval
                )
                
                # Print complete interaction process
                logger.info("\n📝 Interactive Teaching Dialogue Record")
                logger.info("="*60)
                for i, turn in enumerate(dialogue_result.get("dialogue_turns", []), 1):
                    logger.info(f"\n🔄 Turn {i}:")
                    logger.info(f"👨‍🏫 Teacher: {turn['teacher_message']}")
                    logger.info(f"🎓 Student: {turn['student_response']}")
                    logger.info(f"👨‍🏫 Teacher Response: {turn['teacher_response']}")
                    logger.info("-" * 40)
                
                # Record dialogue results
                if "dialogue_turns" in dialogue_result:
                    self.session_data["dialogue_turns"].extend(dialogue_result["dialogue_turns"])
                if self.session_data["dialogue_sessions"]:
                    self.session_data["dialogue_sessions"][-1]["dialogue_result"] = dialogue_result
                
                turns_completed = dialogue_result.get("turns_completed", 0)
                logger.info(f"\n✅ Interactive teaching completed - {turns_completed} dialogue turns")
                
                # Student records dialogue content to knowledge base
                if self.enable_knowledge_retrieval and dialogue_result.get("dialogue_turns"):
                    logger.info("🧠 Student recording dialogue content to knowledge base...")
                    dialogue_content = self._extract_dialogue_content(dialogue_result["dialogue_turns"])
                    
                    student_inputs = {
                        "messages": [("user", dialogue_content)],
                        "mode": "learn",
                        "urls": mcts_result.get("urls", [])
                    }
                    self.student.brain_agent(student_inputs)
                    
                    # Record knowledge retrieval
                    self.session_data["knowledge_retrieved"].append({
                        "content": dialogue_content,
                        "urls": mcts_result.get("urls", []),
                        "timestamp": time.time(),
                        "source": "dialogue_interaction"
                    })
                    logger.info("✅ Dialogue content recorded to student knowledge base")
                
                logger.info("="*60 + "\n")
            else:
                # Fallback to original method
                logger.warning("⚠️ DialogueAgent not initialized, using original dialogue method")
                previous_teacher_message = interactive_content
                dialogue_turns_records = []
                for turn_index in range(1, self.dialogue_turns + 1):
                    # Student responds based on teacher's previous message
                    student_turn = self.student.answer_directly(previous_teacher_message)
                    logger.info(f"🎓 Student Response: {student_turn}")
                    
                    # Teacher processes student response (with optional RAG)
                    teacher_turn = self.teacher.process_student_response(student_turn, use_rag=self.enable_knowledge_retrieval)
                    logger.info(f"👨‍🏫 Teacher Response: {teacher_turn}")
                    
                    # Record this turn
                    turn_record = {
                        "round_index": turn_index,
                        "student_input": student_turn,
                        "teacher_response": teacher_turn,
                        "timestamp": time.time()
                    }
                    dialogue_turns_records.append(turn_record)
                    
                    # Generate natural transition question for next round
                    try:
                        previous_teacher_message = self.teacher.generate_follow_up_question(topic)
                    except Exception:
                        previous_teacher_message = teacher_turn
                # Write to most recent session
                self.session_data["dialogue_turns"].extend(dialogue_turns_records)
                if self.session_data["dialogue_sessions"]:
                    self.session_data["dialogue_sessions"][-1].setdefault("dialogue_turns", []).extend(dialogue_turns_records)
                logger.info("✅ Multi-turn dialogue completed")

        # Student learning (if knowledge retrieval is enabled)
        if self.enable_knowledge_retrieval:
            logger.info("🧠 Student interactive learning...")
            student_inputs = {
                "messages": [("user", interactive_content)],
                "mode": "learn",
                "urls": mcts_result.get("urls", [])
            }
            self.student.brain_agent(student_inputs)
            
            # Record knowledge retrieval
            self.session_data["knowledge_retrieved"].append({
                "content": interactive_content,
                "urls": mcts_result.get("urls", []),
                "timestamp": time.time()
            })
        
        return {
            "summary": interactive_content,
            "urls": mcts_result.get("urls", []),
            "interaction_mode": "interactive",
            "dialogue_session": dialogue_session
        }
    
    def process_interactive_dialogue(self, student_input: str) -> str:
        """Process interactive dialogue"""
        if not self.teacher.dialogue_agent:
            logger.warning("⚠️ Dialogue agent not initialized")
            return "Interactive features not available."
        
        # Process student input
        response = self.teacher.process_student_response(student_input, use_rag=self.enable_knowledge_retrieval)
        
        # Record dialogue
        dialogue_turn = {
            "student_input": student_input,
            "teacher_response": response,
            "timestamp": time.time()
        }
        
        # Add to most recent dialogue session
        if self.session_data["dialogue_sessions"]:
            if "dialogue_turns" not in self.session_data["dialogue_sessions"][-1]:
                self.session_data["dialogue_sessions"][-1]["dialogue_turns"] = []
            self.session_data["dialogue_sessions"][-1]["dialogue_turns"].append(dialogue_turn)
        
        return response
    
    def generate_follow_up_question(self) -> str:
        """Generate follow-up question"""
        topic = self.teacher.sub_goals.get("topic", self.student_question)
        return self.teacher.generate_follow_up_question(topic)
    
    def assess_student_understanding(self, student_response: str) -> Dict:
        """Assess student understanding level"""
        return self.teacher.assess_student_understanding(student_response)
    
    def end_interactive_session(self) -> Dict:
        """End interactive session"""
        return self.teacher.end_interactive_session()
    
    def _extract_dialogue_content(self, dialogue_turns: List[Dict]) -> str:
        """Extract dialogue content for student knowledge base learning"""
        content_parts = []
        content_parts.append("# Interactive Teaching Dialogue Record\n")
        
        for i, turn in enumerate(dialogue_turns, 1):
            content_parts.append(f"## Turn {i}")
            content_parts.append(f"**Teacher**: {turn['teacher_message']}")
            content_parts.append(f"**Student**: {turn['student_response']}")
            content_parts.append(f"**Teacher Response**: {turn['teacher_response']}")
            content_parts.append("")
        
        return "\n".join(content_parts)
    
    def verify_student_knowledge_base(self) -> Dict:
        """Verify student knowledge base content"""
        try:
            if hasattr(self.student, 'knowledge_retriever'):
                # Get knowledge base statistics
                stats = {
                    "total_documents": 0,
                    "recent_additions": 0,
                    "knowledge_sources": []
                }
                
                # Check number of documents in knowledge base
                if hasattr(self.student.knowledge_retriever, 'get_documents'):
                    documents = self.student.knowledge_retriever.get_documents()
                    stats["total_documents"] = len(documents)
                
                # Check recently added knowledge
                if self.session_data.get("knowledge_retrieved"):
                    stats["recent_additions"] = len(self.session_data["knowledge_retrieved"])
                    stats["knowledge_sources"] = list(set([
                        item.get("source", "unknown") 
                        for item in self.session_data["knowledge_retrieved"]
                    ]))
                
                logger.info(f"📊 Student knowledge base status: {stats['total_documents']} documents, {stats['recent_additions']} new additions")
                return stats
            else:
                logger.warning("⚠️ Student knowledge base not available")
                return {"error": "Knowledge base not available"}
        except Exception as e:
            logger.warning(f"⚠️ Unable to verify student knowledge base: {str(e)}")
            return {"error": str(e)}
    
    def evaluate_task_completion(self, task_question: str, task_answer: str) -> Dict:
        """Evaluate task completion with comprehensive tracking"""
        logger.info("📋 Evaluating task completion...")
        
        task_level = self.teacher.evaluate_task(
            sub_objectives=self.teacher.sub_goals,
            student_answer=task_answer,
            question=task_question,
            improved_level=self.teacher.teaching_level,
            improved_score=self.teacher.teaching_score,
            previous_level=self.student.profile.level,
            previous_score=self.student.profile.score,
            task=self.student_question,
            question_type=self.question_type,
            student_profile=self.student.profile.to_dict()
        )
        
        # Handle error states
        if isinstance(task_level, dict) and "status" in task_level and task_level["status"] == "error":
            task_level = {
                "level": self.student.profile.level,
                "score": self.student.profile.score,
                "remark": "Unable to evaluate task. Using previous level."
            }
        
        logger.info(f"✅ Task evaluation completed. [Level: {task_level['level']}, Score: {task_level['score']}]")
        logger.info(f"📝 Teacher feedback: {task_level['remark']}\n")
        
        # Update levels
        self.student.update_student_level(task_level)
        self.teacher.update_teaching_level(self.teacher.improve_level(task_level))
        
        # Task evaluation completed
        
        # Track progress if enabled
        if self.enable_progress_tracking:
            self.session_data["progress_updates"].append({
                "task_question": task_question,
                "task_answer": task_answer,
                "task_level": task_level,
                "timestamp": time.time()
            })
        
        return task_level
    
    def generate_next_question(self) -> str:
        """Generate the next question based on current progress"""
        logger.info("❓ Generating next question...")
        
        next_question = self.teacher.generate_question(
            sub_objectives=self.teacher.sub_goals,
            level=self.teacher.teaching_level,
            score=self.teacher.teaching_score,
            task=self.student_question,
            question_type=self.question_type,
            student_profile=self.student.profile.to_dict()
        )
        
        # Next question generated
        return next_question
    
    def run_session(self) -> None:
        """Run the complete comprehensive teaching session"""
        self.initialize_session()
        current_question = self.generate_initial_question()
        
        logger.info("🎓 STARTING COMPREHENSIVE TEACHING SESSION")
        logger.info("="*80)
        
        for round in range(1, self.rounds + 1):
            logger.info(f"\n🔄 ROUND {round}/{self.rounds}")
            logger.info("="*50)
            logger.info(f"📊 Current student level: {self.student.profile.level}, score: {self.student.profile.score:.2f}")
            
            # First evaluation
            logger.info("📝 FIRST EVALUATION")
            logger.info("-" * 30)
            logger.info(f"Teacher question: {current_question}")
            
            # Track question
            self.session_data["questions_asked"].append({
                "round": round,
                "question": current_question,
                "timestamp": time.time()
            })
            
            # Student answer
            student_answer = self.student.answer_directly(current_question)
            logger.info(f"Student answer: {student_answer}")
            
            # Track answer
            self.session_data["answers_given"].append({
                "round": round,
                "answer": student_answer,
                "timestamp": time.time()
            })
            
            # Evaluate and update
            updated_level = self.evaluate_student_answer(current_question, student_answer)
            
            # Teaching based on interaction mode
            if self.student.profile.interaction_mode == "interactive":
                self.conduct_interactive_teaching(current_question, student_answer, updated_level)
            elif self.student.profile.interaction_mode == "mixed":
                # First traditional teaching, then interactive teaching
                self.conduct_teaching_with_mcts(current_question, student_answer, updated_level)
                self.conduct_interactive_teaching(current_question, student_answer, updated_level)
            else:
                # Passive mode (default)
                self.conduct_teaching_with_mcts(current_question, student_answer, updated_level)
            
            # Second evaluation
            logger.info("📋 SECOND EVALUATION")
            logger.info("-" * 30)
            
            # Generate and answer task question
            task_question = self.teacher.generate_task(
                level=self.teacher.teaching_level,
                score=self.teacher.teaching_score,
                sub_objectives=self.teacher.sub_goals,
                task=self.student_question,
                question_type=self.question_type,
                student_profile=self.student.profile.to_dict()
            )
            logger.info(f"Teacher task question: {task_question}")
            
            task_answer = self.student.answer_directly(task_question)
            logger.info(f"Student task answer:\n{task_answer}\n")
            
            # Evaluate task completion
            task_level = self.evaluate_task_completion(task_question, task_answer)
            
            # Generate next question for next round
            if round < self.rounds:
                current_question = self.generate_next_question()
        
        # Verify student knowledge base
        self.verify_student_knowledge_base()
        
        # Final session summary
        self._generate_session_summary(task_level)
    
    def _generate_session_summary(self, final_level: Dict) -> None:
        """Generate comprehensive session summary"""
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        
        logger.info("\n" + "="*80)
        logger.info("📊 COMPREHENSIVE TEACHING SESSION SUMMARY")
        logger.info("="*80)
        
        # Student progress
        logger.info("🎓 STUDENT PROGRESS:")
        logger.info(f"  • Final Level: {self.student.profile.level}")
        logger.info(f"  • Final Score: {self.student.profile.score}")
        logger.info(f"  • Final Feedback: {final_level['remark']}")
        
        # Session statistics
        logger.info("\n📈 SESSION STATISTICS:")
        logger.info(f"  • Total Rounds: {self.rounds}")
        logger.info(f"  • Questions Asked: {len(self.session_data['questions_asked'])}")
        logger.info(f"  • Answers Given: {len(self.session_data['answers_given'])}")
        logger.info(f"  • Evaluations: {len(self.session_data['evaluations'])}")
        logger.info(f"  • Teaching Content: {len(self.session_data['teaching_content'])}")
        logger.info(f"  • Knowledge Retrieved: {len(self.session_data['knowledge_retrieved'])}")
        logger.info(f"  • Session Duration: {duration:.2f} seconds")
        
        # Knowledge base statistics
        if self.enable_knowledge_retrieval:
            logger.info("\n🧠 KNOWLEDGE BASE STATISTICS:")
            try:
                documents = self.knowledge_base.get_documents()
                logger.info(f"  • Total Documents: {len(documents)}")
                logger.info(f"  • Knowledge Retrievals: {len(self.session_data['knowledge_retrieved'])}")
            except:
                logger.info("  • Knowledge base statistics unavailable")
        
        # Learning preferences
        logger.info("\n⚙️ LEARNING PREFERENCES:")
        logger.info(f"  • Teaching Style: {self.student.profile.teaching_style}")
        logger.info(f"  • Question Frequency: {self.student.profile.question_frequency}")
        logger.info(f"  • Interaction Mode: {self.student.profile.interaction_mode}")
        
        logger.info("\n🎉 COMPREHENSIVE TEACHING SESSION COMPLETED!")
        logger.info("="*80)
        
        # Save session data
        self._save_session_data()
    
    def _save_session_data(self) -> None:
        """Save comprehensive session data"""
        try:
            session_file = f"./log/session_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(self.session_data, f, indent=2, ensure_ascii=False)
            logger.info(f"💾 Session data saved to: {session_file}")
        except Exception as e:
            logger.warning(f"⚠️ Failed to save session data: {str(e)}")

def setup_environment() -> None:
    """Setup environment variables and create necessary directories"""
    # Load environment variables from .env file
    load_dotenv()
    
    # Debug: Check if environment variables are loaded
    logger.info(f"🔧 Environment variables:")
    logger.info(f"  • OPENAI_API_KEY: {'Set' if os.getenv('OPENAI_API_KEY') else 'Not set'}")
    logger.info(f"  • OPENAI_BASE_URL: {os.getenv('OPENAI_BASE_URL', 'Not set')}")
    
    # Set default base-url if not set
    if not os.getenv("OPENAI_BASE_URL"):
        os.environ["OPENAI_BASE_URL"] = "http://your-server:3888/v1"
        logger.info("  • Using default OPENAI_BASE_URL")
    
    # Ensure vLLM env (client should not use 0.0.0.0; use localhost)
    if not os.getenv("VLLM_BASE_URL"):
        os.environ["VLLM_BASE_URL"] = "http://your-vllm-server:8000/v1"
        logger.info("  • Using default VLLM_BASE_URL")
    if not os.getenv("VLLM_API_KEY"):
        os.environ["VLLM_API_KEY"] = "dummy-key"
        logger.info("  • Using default VLLM_API_KEY=dummy-key")

    # Create necessary directories
    os.makedirs("./data/student_chroma_db", exist_ok=True)
    os.makedirs("./data/archive", exist_ok=True)
    os.makedirs("./log", exist_ok=True)
    os.makedirs("./data/knowledge", exist_ok=True)

def validate_yaml_config() -> None:
    """Validate YAML configuration and log model assignments"""
    try:
        agent_config = load_agent_config()
        
        logger.info("\n🔧 YAML CONFIGURATION VALIDATION")
        logger.info("="*50)
        
        # Log agent configurations (for Teacher)
        logger.info("👨‍🏫 TEACHER AGENTS:")
        for agent_name, config in agent_config["agents"].items():
            logger.info(f"  • {agent_name}: {config['model']} (temp: {config.get('temperature', 0.7)})")
        
        # Log student configuration
        student_config = agent_config["student"]
        logger.info(f"🎓 STUDENT: {student_config['model']} (temp: {student_config.get('temperature', 0.7)})")
        
        # Log student embedding configuration
        embedding_config = student_config.get("embedding", {})
        if embedding_config:
            logger.info(f"🧠 STUDENT EMBEDDING: {embedding_config.get('model', 'text-embedding-3-small')} (base_url: {embedding_config.get('base_url', 'Not set')})")
        else:
            logger.info("🧠 STUDENT EMBEDDING: Using student config (no separate embedding config)")
        
        # Log multimodal configuration
        if "multimodal" in agent_config:
            multimodal_config = agent_config["multimodal"]
            logger.info(f"🖼️ MULTIMODAL: {multimodal_config['model']} (base_url: {multimodal_config.get('base_url', 'Not set')})")
            
            # Log processing modes
            processing_modes = multimodal_config.get("processing_modes", {})
            if processing_modes:
                logger.info("🔄 PROCESSING MODES:")
                multimodal_mode = processing_modes.get("multimodal_mode", {})
                ocr_gpt_mode = processing_modes.get("ocr_gpt_mode", {})
                logger.info(f"  • Multimodal mode: {'Enabled' if multimodal_mode.get('enabled', True) else 'Disabled'}")
                logger.info(f"  • OCR+GPT mode: {'Enabled' if ocr_gpt_mode.get('enabled', True) else 'Disabled'}")
        
        logger.info("="*50 + "\n")
        
    except Exception as e:
        logger.warning(f"⚠️ YAML configuration validation failed: {str(e)}")
        logger.info("Using fallback configuration...")

def display_multimodal_mode_info(teacher) -> None:
    """Display current multimodal processing mode information"""
    if hasattr(teacher, 'multimodal_agent') and teacher.multimodal_agent:
        logger.info("\n🖼️ MULTIMODAL PROCESSING MODE INFO")
        logger.info("="*50)
        
        # Display processing mode configuration
        if hasattr(teacher.multimodal_agent, 'processing_modes'):
            modes = teacher.multimodal_agent.processing_modes
            logger.info("📋 Available processing modes:")
            logger.info(f"  • Multimodal mode: {'✅ Enabled' if modes.get('multimodal_mode', {}).get('enabled', True) else '❌ Disabled'}")
            logger.info(f"  • OCR+GPT mode: {'✅ Enabled' if modes.get('ocr_gpt_mode', {}).get('enabled', True) else '❌ Disabled'}")
            
            # Display currently selected mode
            current_mode = os.getenv("MULTIMODAL_PROCESSING_MODE", "auto")
            logger.info(f"🎯 Currently selected mode: {current_mode}")
            
            if current_mode == "auto":
                logger.info("  • Auto mode: Prioritize multimodal, fallback to OCR+GPT on failure")
            elif current_mode == "multimodal":
                logger.info("  • Multimodal mode: Direct use of Qwen2.5-VL-7B-Instruct")
            elif current_mode == "ocr_gpt":
                logger.info("  • OCR+GPT mode: Use OCR to extract text, then analyze with GPT")
        else:
            logger.warning("⚠️ Processing mode configuration not found")
        
        logger.info("="*50 + "\n")
    else:
        logger.warning("⚠️ Multimodal agent not initialized")

def create_llm(model_name: str) -> OpenAILLM:
    """Create and return an OpenAI LLM instance using YAML configuration"""
    agent_config = load_agent_config()
    
    # Get model configuration from YAML
    if model_name == "student":
        model_config = agent_config["student"]
    else:
        # Use specific agent configuration
        model_config = agent_config["agents"].get(model_name)
        if not model_config:
            raise ValueError(f"Unknown model configuration: {model_name}")
    
    llm_config = LLMConfig(
        api_key=model_config["api_key"],
        base_url=model_config["base_url"],
        model=model_config["model"],
        temperature=model_config.get("temperature", 0.7)
    )
    
    logger.info(f"🤖 Created LLM: {model_config['model']} (temperature: {llm_config.temperature})")
    
    return OpenAILLM(
        api_key=llm_config.api_key,
        base_url=llm_config.base_url,
        model=llm_config.model
    )

def create_teacher(knowledge_base=None) -> Teacher:
    """Create and return a Teacher instance using agents configuration"""
    agent_config = load_agent_config()
    
    logger.info("👨‍🏫 Creating Teacher with agents configuration...")
    for agent_name, config in agent_config["agents"].items():
        logger.info(f"  • {agent_name}: {config['model']}")
    
    # Create teacher with knowledge base
    teacher = Teacher(
        config=agent_config["agents"],
        teaching_config=TeachingConfig(
            level="memory",
            score=0.2,
            question_type="normal"
        ),
        knowledge_base=knowledge_base
    )
    
    # Initialize dialogue agent to use vLLM explicitly (align with dpo_teaching_demo)
    vllm_base_url = os.getenv("VLLM_BASE_URL", "http://your-vllm-server:8000/v1")
    vllm_api_key = os.getenv("VLLM_API_KEY", "dummy-key")
    logger.info(f"🤖 Using vLLM for dialogue: base_url={vllm_base_url}")
    dpo_client = VLLMClient(
        api_key=vllm_api_key,
        base_url=vllm_base_url,
        model="dpo-8b",
        temperature=0.7,
        max_tokens=2048
    )
    # If teacher has dialogue_agent, inject vLLM client; otherwise initialize then inject
    try:
        if not getattr(teacher, 'dialogue_agent', None) and "vllm" in agent_config:
            teacher.init_dialogue_agent(agent_config["vllm"])  # ensure agent exists
        if getattr(teacher, 'dialogue_agent', None):
            teacher.dialogue_agent.llm = dpo_client
            logger.info("✅ Dialogue agent LLM set to vLLM (dpo-8b)")
    except Exception as e:
        logger.warning(f"⚠️ Failed to initialize vLLM dialogue agent: {str(e)}")
    
    # Initialize multimodal agent if multimodal config is available
    if "multimodal" in agent_config:
        logger.info("🖼️ Initializing multimodal agent...")
        teacher.init_multimodal_agent(agent_config["multimodal"])
    
    return teacher

def create_student() -> Student:
    """Create and return a Student instance using YAML configuration"""
    # Create student-specific LLM using YAML config
    student_llm = create_llm("student")
    
    # Get student embedding configuration from YAML
    agent_config = load_agent_config()
    student_config = agent_config["student"]
    embedding_config = student_config.get("embedding", {})
    
    # Use embedding config if available, otherwise fallback to student config
    embedding_api_key = embedding_config.get("api_key", student_config["api_key"])
    embedding_base_url = embedding_config.get("base_url", student_config["base_url"])
    
    logger.info(f"🧠 Student embedding: {embedding_config.get('model', 'text-embedding-3-small')} (base_url: {embedding_base_url})")
    
    vector_store_config = VectorStoreConfig(
        persist_directory="./data/student_chroma_db",
        collection_name="student-brain"
    )
    
    teaching_config = TeachingConfig(
        level="memory",
        score=0.2,
        question_type="normal"
    )
    
    # Create student profile
    student_profile = StudentProfile(
        initial_level="memory",
        initial_score=0.2,
        teaching_style="detailed",
        question_frequency="high",
        interaction_mode="passive"
    )
    
    return Student(
        llm=student_llm,
        api_key=embedding_api_key,  # Use embedding API key
        base_url=embedding_base_url,  # Use embedding base URL
        vector_store_config=vector_store_config,
        teaching_config=teaching_config,
        teaching_style=student_profile.teaching_style,
        question_frequency=student_profile.question_frequency,
        interaction_mode=student_profile.interaction_mode
    )

def create_teaching_strategy_agent() -> TeachingStrategyAgent:
    """Create and return a TeachingStrategyAgent instance using YAML configuration"""
    # Create teaching strategy-specific LLM using YAML config
    strategy_llm = create_llm("teaching_strategy")
    
    agent_config = AgentConfig(
        model=strategy_llm.model,
        api_key=strategy_llm.api_key,
        base_url=strategy_llm.base_url
    )
    return TeachingStrategyAgent(llm=strategy_llm, config=agent_config)

def create_knowledge_base() -> EnhancedKnowledgeBase:
    """Create and return an Enhanced KnowledgeBase instance for student learning"""
    vector_store_config = VectorStoreConfig(
        persist_directory="./data/student_chroma_db",
        collection_name="student-brain"
    )
    
    # Create enhanced knowledge base for student learning
    knowledge_base = EnhancedKnowledgeBase(
        txt_file="./data/knowledge/student_init.txt",
        vector_store_config=vector_store_config,
        persist_directory="./data/student_chroma_db",
        collection_name="student-brain"
    )
    
    return knowledge_base

def main():
    """Main function to run the comprehensive teaching demo"""
    # Setup environment
    setup_environment()
    
    # Validate YAML configuration
    validate_yaml_config()
    
    # Multimodal processing mode configuration
    MULTIMODAL_PROCESSING_MODE = os.getenv("MULTIMODAL_PROCESSING_MODE", "multimodal")  # auto, multimodal, ocr_gpt
    logger.info(f"🖼️ Multimodal processing mode: {MULTIMODAL_PROCESSING_MODE}")
    
    # Create components using YAML configuration
    logger.info("🔧 Creating components using YAML configuration...")
    
    # Create knowledge base first
    knowledge_base = create_knowledge_base()
    knowledge_base.load_documents()
    logger.info(f"📚 Enhanced knowledge base loaded with {len(knowledge_base.get_documents())} documents")
    
    # Create teacher using agents configuration with knowledge base
    teacher = create_teacher(knowledge_base=knowledge_base)
    
    # Display multimodal mode information
    display_multimodal_mode_info(teacher)
    
    # Process multimodal knowledge if available
    if os.path.exists("./data/knowledge"):
        logger.info("🖼️ Processing multimodal knowledge...")
        
        # Process multimodal files
        multimodal_files = [
            "./data/knowledge/ppt.png",
            "./data/knowledge/textbook.pdf"
        ]
        
        processed_multimodal_content = []
        
        for file_path in multimodal_files:
            if os.path.exists(file_path):
                logger.info(f"📁 Processing multimodal file: {file_path}")
                
                # Execute based on mode: multimodal → images use multimodal; PDF uses local parsing
                # ocr_gpt → image OCR + GPT; PDF parsing + GPT
                try:
                    if not hasattr(teacher, 'multimodal_agent') or not teacher.multimodal_agent:
                        logger.warning("⚠️ Multimodal agent not initialized, skipping file")
                        continue
                    mm_agent = teacher.multimodal_agent
                    mm_proc = getattr(mm_agent, 'multimodal_processor', None)
                    if not mm_proc:
                        logger.warning("⚠️ Multimodal processor not initialized, skipping file")
                        continue
                    
                    # Ensure fallback LLM exists
                    fallback_llm = getattr(mm_agent.multimodal_client, 'fallback_llm', None)
                    if not fallback_llm:
                        from src.llm.openai import OpenAILLM
                        fallback_llm = OpenAILLM(
                            api_key=os.getenv("OPENAI_API_KEY", "dummy-key"),
                            base_url=os.getenv("OPENAI_BASE_URL", "http://your-server:8000/v1"),
                            model=os.getenv("OPENAI_FALLBACK_MODEL", "gpt-3.5-turbo")
                        )
                        mm_agent.multimodal_client.fallback_llm = fallback_llm
                        logger.info("✅ Fallback LLM configured for OCR/PDF summarization")
                    
                    lower = file_path.lower()
                    summary_content = ""
                    
                    if MULTIMODAL_PROCESSING_MODE == "multimodal" and not lower.endswith('.pdf'):
                        # Images use multimodal endpoint (consistent with test script)
                        mm_result = mm_agent.analyze_with_configured_mode(
                            image_path=file_path,
                            prompt="Please analyze this teaching material content, extract key knowledge points and teaching highlights",
                            preferred_mode="multimodal"
                        )
                        if mm_result.get("success"):
                            summary_content = mm_result.get("result", "")
                        else:
                            logger.warning(f"⚠️ Multimodal analysis failed, switching to OCR+GPT: {file_path}")
                    
                    if not summary_content:
                        # When PDF or multimodal fails: local parsing + GPT
                        extracted_text = ""
                        if lower.endswith('.pdf'):
                            try:
                                pdf_res = mm_proc.pdf_processor.extract_text_from_pdf(file_path)
                                if isinstance(pdf_res, dict) and pdf_res.get("success"):
                                    extracted_text = pdf_res.get("extracted_text", "")
                                else:
                                    logger.warning(f"⚠️ PDF extraction failed: {file_path}")
                            except Exception as e:
                                logger.warning(f"❌ PDF processing failed {file_path}: {str(e)}")
                        else:
                            try:
                                ocr_res = mm_proc.ocr_processor.extract_text_from_image(file_path)
                                if isinstance(ocr_res, dict) and ocr_res.get("success"):
                                    extracted_text = ocr_res.get("extracted_text", "")
                                else:
                                    logger.warning(f"⚠️ OCR extraction failed: {file_path}")
                            except Exception as e:
                                logger.warning(f"❌ OCR processing failed {file_path}: {str(e)}")
                        
                        if extracted_text:
                            prompt = (
                                "Based on the following teaching material text, extract 'key knowledge points', 'important terms/definitions', 'examples/step highlights', "
                                "and generate a concise summary suitable for teacher reference (no more than 300 words):\n\n"
                                f"Material text:\n{extracted_text}\n\n"
                            )
                            try:
                                summary_content = fallback_llm.generate(prompt)
                            except Exception as e:
                                logger.warning(f"⚠️ Fallback LLM summary generation failed: {str(e)}")
                                summary_content = extracted_text[:800]
                    
                    if summary_content:
                        processed_multimodal_content.append({
                            "file_path": file_path,
                            "content": summary_content,
                            "mode_used": "ocr_gpt",
                            "type": "teacher_reference"
                        })
                        logger.info(f"✅ Generated teacher reference text (ocr/pdf+gpt): {file_path}")
                    else:
                        logger.warning(f"⚠️ Failed to generate teacher reference text: {file_path}")
                except Exception as e:
                    logger.warning(f"⚠️ Teacher reference generation exception: {file_path} - {str(e)}")
        
        # Save processed multimodal content as teacher reference
        if processed_multimodal_content:
            teacher_reference_file = "./data/knowledge/teacher_multimodal_reference.txt"
            with open(teacher_reference_file, 'w', encoding='utf-8') as f:
                f.write("# Teacher Multimodal Reference Materials\n\n")
                for i, content in enumerate(processed_multimodal_content, 1):
                    f.write(f"## Material {i}: {os.path.basename(content['file_path'])}\n")
                    f.write(f"**Processing Mode**: {content['mode_used']}\n")
                    f.write(f"**Content**:\n{content['content']}\n\n")
            logger.info(f"📚 Teacher multimodal reference materials saved: {teacher_reference_file}")
        
        # Get knowledge base statistics
        stats = knowledge_base.get_statistics()
        logger.info(f"📊 Knowledge base statistics: Total documents={stats['total_documents']}, Multimodal documents={stats['multimodal_documents']}")
    
    # Create student with student-specific LLM
    student = create_student()
    
    # Create teaching strategy agent with strategy-specific LLM
    teaching_strategy_agent = create_teaching_strategy_agent()
    
    logger.info("✅ All components created successfully!")
    
    # Comprehensive teaching session configuration
    student_question = "Can you teach me about Python decorators and how to use them?"
    
    # Teacher knowledge files (for teaching strategy reference)
    teacher_knowledge_files = [
        "./data/knowledge/python_basics.txt",
        "./data/knowledge/teacher_multimodal_reference.txt",  # Multimodal reference materials
        # Add more teacher knowledge files here
    ]
    
    # Student knowledge files (for student learning)
    student_knowledge_files = [
        "./data/knowledge/student_init.txt",
        # Add more student knowledge files here
    ]
    
    # Create comprehensive teaching session
    session = ComprehensiveTeachingSession(
        teacher=teacher,
        student=student,
        teaching_strategy_agent=teaching_strategy_agent,
        knowledge_base=knowledge_base,
        student_question=student_question,
        rounds=3,  # More rounds for comprehensive learning
        question_type="normal",
        # gt_answer="A decorator is a function that takes another function and extends its behavior without explicitly modifying it.",
        show_mcts_content=True,
        show_knowledge_base=True,
        teaching_style="detailed",  # Detailed explanations
        question_frequency="high",   # High frequency questions
        interaction_mode="passive",  # Interactive learning, passive
        dialogue_turns=5,  # Number of dialogue turns (increased for complete teaching)
        teacher_knowledge_files=teacher_knowledge_files,
        student_knowledge_files=student_knowledge_files,
        enable_knowledge_retrieval=True,  # Enable knowledge base
        enable_progress_tracking=True     # Enable progress tracking
    )
    
    # Run comprehensive teaching session
    session.run_session()

if __name__ == "__main__":
    main()
