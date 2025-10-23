from typing import Dict, Optional, List
from src.llm.base import BaseLLM
from src.core.student.knowledge_retriever import KnowledgeRetriever
from src.core.student.response_generator import ResponseGenerator
from src.utils.config.config import VectorStoreConfig, TeachingConfig
from src.core.student.student_profile import StudentProfile
from langchain_openai import OpenAIEmbeddings
import time
import logging

logger = logging.getLogger(__name__)

class Student:
    """Main Student class that combines all student components."""
    
    def __init__(
        self,
        llm: BaseLLM,
        api_key: str,
        base_url: str,
        vector_store_config: Optional[VectorStoreConfig] = None,
        teaching_config: Optional[TeachingConfig] = None,
        teaching_style: str = "medium",
        question_frequency: str = "medium",
        interaction_mode: str = "interactive"
    ):
        self.llm = llm
        self.config = teaching_config or TeachingConfig()
        
        # Initialize student profile
        self.profile = StudentProfile(
            initial_level=self.config.level,
            initial_score=self.config.score,
            teaching_style=teaching_style,
            question_frequency=question_frequency,
            interaction_mode=interaction_mode
        )
        
        # Initialize components
        self.knowledge_retriever = KnowledgeRetriever(
            persist_directory=vector_store_config.persist_directory,
            collection_name=vector_store_config.collection_name,
            embedding_model=OpenAIEmbeddings(
                openai_api_key=api_key,
                openai_api_base=base_url
            )
        )
        self.response_generator = ResponseGenerator(
            llm=self.llm,
            knowledge_retriever=self.knowledge_retriever
        )
        
        # Initialize state
        self.questions = []
        self.mode = "normal"
        self.urls = []
        self.student_info = None
        
        # Initialize dialogue state
        self.conversation_history = []
        self.current_dialogue_session = None
        self.dialogue_context = ""
    
    @property
    def level(self) -> str:
        """Get the current student level."""
        return self.profile.level
    
    @property
    def score(self) -> float:
        """Get the current student score."""
        return self.profile.score
    
    @property
    def teaching_style(self) -> str:
        """Get the student's preferred teaching style."""
        return self.profile.teaching_style
    
    @property
    def question_frequency(self) -> str:
        """Get the student's preferred question frequency."""
        return self.profile.question_frequency
    
    @property
    def interaction_mode(self) -> str:
        """Get the student's preferred interaction mode."""
        return self.profile.interaction_mode
    
    def update_student_level(self, level_json: Dict) -> None:
        """Update the student's level and score."""
        self.profile.update_level(level_json["level"], "Updated from level assessment")
        self.profile.update_score(level_json["score"], "Updated from score assessment")
        
        # Keep config in sync for backward compatibility
        self.config.level = level_json["level"]
        self.config.score = level_json["score"]
    
    def get_profile_history(self) -> Dict:
        """Get the complete profile history."""
        return self.profile.to_dict()
    
    def answer_directly(self, question: str) -> str:
        """Generate a direct answer to a question."""
        return self.response_generator.answer_directly(question)
    
    def grade_knowledge(self, state: Dict) -> str:
        """Grade the knowledge relevance."""
        return self.response_generator.grade_knowledge(state)
    
    def brain_agent(self, state: Dict) -> Dict:
        """Process the student's brain state."""
        return self.response_generator.brain_agent(state)
    
    def archive_knowledge(self, archive_dir: str) -> None:
        """Archive the student's knowledge base."""
        self.knowledge_retriever.archive_knowledge(archive_dir)
    
    def load_archived_vectorstore(self, archive_dir: str) -> None:
        """Load archived vectorstore data."""
        self.knowledge_retriever.load_archived_vectorstore(archive_dir)
    
    def get_retriever(self) -> None:
        """Create a retriever tool using the knowledge base."""
        self.knowledge_retriever.get_retriever()
    
    def start_dialogue_session(self, topic: str, teaching_context: str = "") -> None:
        """Start a new dialogue session with the teacher."""
        self.current_dialogue_session = {
            "topic": topic,
            "teaching_context": teaching_context,
            "start_time": time.time(),
            "turns": 0
        }
        self.conversation_history = []
        self.dialogue_context = teaching_context
        logger.info(f"🎓 Student started dialogue session on topic: {topic}")
    
    def respond_to_teacher(self, teacher_message: str, use_knowledge: bool = True) -> str:
        """Respond to teacher's message in dialogue context."""
        if not self.current_dialogue_session:
            logger.warning("⚠️ No active dialogue session, starting default session")
            self.start_dialogue_session("general", "")
        
        # Add teacher message to conversation history
        self.conversation_history.append({
            "role": "teacher",
            "content": teacher_message,
            "timestamp": time.time()
        })
        
        # Generate student response
        if use_knowledge:
            # Use knowledge base for context-aware response
            student_response = self._generate_contextual_response(teacher_message)
        else:
            # Direct response without knowledge base
            student_response = self._generate_direct_response(teacher_message)
        
        # Add student response to conversation history
        self.conversation_history.append({
            "role": "student",
            "content": student_response,
            "timestamp": time.time()
        })
        
        # Update session statistics
        self.current_dialogue_session["turns"] += 1
        
        # Simplify student response logging
        response_preview = student_response[:80] + "..." if len(student_response) > 80 else student_response
        logger.info(f"🎓 Student response: {response_preview}")
        return student_response
    
    def _generate_contextual_response(self, teacher_message: str) -> str:
        """Generate response using knowledge base context."""
        # Retrieve relevant knowledge
        retrieved_docs = self.knowledge_retriever.search(teacher_message)
        context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        
        # Build conversation context
        conversation_context = self._get_conversation_context()
        
        system_prompt = f"""You are a student engaged in an interactive learning dialogue with your teacher. 
        
Current Learning Context: {self.dialogue_context}
Relevant Knowledge: {context}
Recent Conversation: {conversation_context}

Instructions:
1. Respond naturally and helpfully to the teacher's message
2. Show your understanding and ask clarifying questions when needed
3. Demonstrate learning progress based on the conversation
4. Keep responses concise but informative
5. Show engagement and curiosity about the topic

Teacher's message: {teacher_message}"""
        
        return self.llm.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": teacher_message}
        ])
    
    def _generate_direct_response(self, teacher_message: str) -> str:
        """Generate direct response without knowledge base."""
        conversation_context = self._get_conversation_context()
        
        system_prompt = f"""You are a student in an interactive learning dialogue. 
        
Current Learning Context: {self.dialogue_context}
Recent Conversation: {conversation_context}

Respond naturally to the teacher's message, showing understanding and engagement."""
        
        return self.llm.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": teacher_message}
        ])
    
    def _get_conversation_context(self, max_turns: int = 6) -> str:
        """Get recent conversation context."""
        recent_history = self.conversation_history[-max_turns:]
        context_parts = []
        
        for msg in recent_history:
            role = "Teacher" if msg["role"] == "teacher" else "Student"
            content = msg["content"][:150] + "..." if len(msg["content"]) > 150 else msg["content"]
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def get_conversation_history(self) -> List[Dict]:
        """Get the complete conversation history."""
        return self.conversation_history.copy()
    
    def end_dialogue_session(self) -> Dict:
        """End the current dialogue session and return summary."""
        if not self.current_dialogue_session:
            return {"status": "no_session", "message": "No active dialogue session"}
        
        session_summary = {
            "topic": self.current_dialogue_session["topic"],
            "turns": self.current_dialogue_session["turns"],
            "duration": time.time() - self.current_dialogue_session["start_time"],
            "conversation_history": self.conversation_history,
            "end_time": time.time()
        }
        
        # Reset session
        self.current_dialogue_session = None
        self.conversation_history = []
        self.dialogue_context = ""
        
        logger.info(f"🎓 Student ended dialogue session - {session_summary['turns']} turns")
        return session_summary
    
    def update_dialogue_context(self, new_context: str) -> None:
        """Update the dialogue context for better responses."""
        self.dialogue_context = new_context
        logger.info("🎓 Student dialogue context updated") 