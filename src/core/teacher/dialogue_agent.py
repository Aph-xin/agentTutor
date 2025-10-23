from typing import Dict, List, Optional, Any
from src.core.teacher.base_agent import BaseAgent, AgentConfig
from src.llm.vllm import VLLMClient
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.core.teacher.dialogue_session import DialogueSession
import logging
import time

logger = logging.getLogger(__name__)

class DialogueAgent(BaseAgent):
    """Dialogue agent responsible for handling interactive teaching conversations"""
    
    def __init__(self, llm: VLLMClient, config: AgentConfig, knowledge_base: Optional[KnowledgeBase] = None):
        super().__init__(llm, config)
        self.knowledge_base = knowledge_base
        self.conversation_history = []
        self.teaching_context = ""
        self.current_topic = ""
        self.current_session = None
        
    def start_dialogue_session(self, teaching_context: str, topic: str) -> None:
        """Start a new dialogue session"""
        self.teaching_context = teaching_context
        self.current_topic = topic
        self.conversation_history = []
        
        # Create new dialogue session
        self.current_session = DialogueSession(topic, teaching_context)
        
        # Initialize dialogue
        initial_message = self._generate_initial_dialogue_message()
        self.conversation_history.append({
            "role": "assistant", 
            "content": initial_message,
            "timestamp": time.time()
        })
        
        logger.info(f"🎯 Started dialogue session - Topic: {topic}")
        logger.info(f"📚 Teaching context: {teaching_context[:100]}...")
    
    def _generate_initial_dialogue_message(self) -> str:
        """Generate initial dialogue message"""
        initial_prompt = f"""Based on the following teaching content, generate a friendly opening statement to start the instructional conversation:

Teaching Content:
{self.teaching_context}

Topic: {self.current_topic}

Please generate a natural and friendly opening that:
1. Welcomes the student to the topic
2. Shows enthusiasm about teaching the subject
3. Introduces the main concepts from the teaching content
4. Encourages student participation and questions

Keep it conversational and engaging."""
        
        return self.llm.generate(initial_prompt)
    
    def process_student_input(self, student_input: str, use_rag: bool = True) -> str:
        """Process student input and generate response"""
        # If RAG is enabled, retrieve relevant context
        rag_context = []
        if use_rag and self.knowledge_base:
            rag_context = self._retrieve_relevant_context(student_input)
            if rag_context:
                logger.info(f"🔍 Retrieved {len(rag_context)} relevant contexts")
        
        # Generate dialogue response
        response = self.llm.generate_dialogue_turn(
            student_input=student_input,
            teaching_context=self.teaching_context,
            conversation_history=self._format_conversation_history(),
            context=rag_context
        )
        
        # Record conversation history
        self.conversation_history.append({
            "role": "user", 
            "content": student_input,
            "timestamp": time.time()
        })
        self.conversation_history.append({
            "role": "assistant", 
            "content": response,
            "timestamp": time.time()
        })
        
        # Simplify teacher response logging
        response_preview = response[:80] + "..." if len(response) > 80 else response
        logger.info(f"🤖 Teacher response: {response_preview}")
        return response
    
    def conduct_dialogue_with_student(self, student, max_turns: int = 3, use_rag: bool = True) -> Dict:
        """Conduct multi-turn dialogue with Student object"""
        logger.info(f"🗣️ Starting multi-turn dialogue (max {max_turns} turns)")
        
        # Ensure student has active dialogue session
        if not student.current_dialogue_session:
            student.start_dialogue_session(self.current_topic, self.teaching_context)
        
        # Ensure teacher has active dialogue session
        if not self.current_session:
            self.start_dialogue_session(self.teaching_context, self.current_topic)
        
        dialogue_turns = []
        
        for turn in range(1, max_turns + 1):
            # Teacher generates message
            if turn == 1:
                # First turn uses initial dialogue message
                teacher_message = self.conversation_history[-1]["content"] if self.conversation_history else self._generate_initial_dialogue_message()
            else:
                # Subsequent turns generate follow-up questions
                teacher_message = self.generate_follow_up_question(self.current_topic)
            
            # Student responds
            student_response = student.respond_to_teacher(teacher_message, use_knowledge=use_rag)
            
            # Teacher processes student response
            teacher_response = self.process_student_input(student_response, use_rag=use_rag)
            
            # Record this turn's dialogue to session management
            turn_record = self.current_session.add_turn(
                teacher_message, student_response, teacher_response
            )
            dialogue_turns.append(turn_record)
            
            # Use session management to determine if dialogue should continue
            if not self.current_session.should_continue_dialogue(student_response, max_turns):
                logger.info(f"🛑 Dialogue ended at turn {turn}")
                break
        
        # Generate dialogue summary
        dialogue_summary = self._generate_dialogue_summary(dialogue_turns)
        
        # End session
        student_session_summary = student.end_dialogue_session()
        teacher_session_summary = self.current_session.end_session()
        
        return {
            "turns_completed": len(dialogue_turns),
            "dialogue_turns": dialogue_turns,
            "summary": dialogue_summary,
            "student_session": student_session_summary,
            "teacher_session": teacher_session_summary,
            "session_stats": self.current_session.get_session_stats()
        }
    
    def _should_end_dialogue(self, student_response: str, current_turn: int, max_turns: int) -> bool:
        """Determine if dialogue should end"""
        # Simple end conditions, can be extended as needed
        if current_turn >= max_turns:
            return True
        
        # Check if student indicates understanding or satisfaction
        end_indicators = ["understood", "got it", "clear", "thanks", "ok", "good", "perfect", "completely understand"]
        if any(indicator in student_response.lower() for indicator in end_indicators):
            return True
        
        return False
    
    def _generate_dialogue_summary(self, dialogue_turns: List[Dict]) -> str:
        """Generate dialogue summary"""
        summary_prompt = f"""Based on the following multi-turn dialogue, generate a teaching summary:

Number of dialogue turns: {len(dialogue_turns)}
Topic: {self.current_topic}

Dialogue Content:
{self._format_dialogue_turns(dialogue_turns)}

Please generate a summary that includes:
1. Main learning content
2. Student performance
3. Areas for improvement
4. Suggestions for next steps"""
        
        return self.llm.generate(summary_prompt)
    
    def _format_dialogue_turns(self, dialogue_turns: List[Dict]) -> str:
        """Format dialogue turns"""
        formatted_turns = []
        for turn in dialogue_turns:
            formatted_turns.append(f"Turn {turn['turn']}:")
            formatted_turns.append(f"Teacher: {turn['teacher_message']}")
            formatted_turns.append(f"Student: {turn['student_response']}")
            formatted_turns.append(f"Teacher Response: {turn['teacher_response']}")
            formatted_turns.append("---")
        
        return "\n".join(formatted_turns)
    
    def _retrieve_relevant_context(self, query: str, top_k: int = 3) -> List[str]:
        """Retrieve relevant context from knowledge base"""
        if not self.knowledge_base:
            return []
        
        try:
            # Use knowledge base to retrieve relevant documents
            documents = self.knowledge_base.similarity_search(query, k=top_k)
            return [doc.page_content for doc in documents]
        except Exception as e:
            logger.warning(f"RAG retrieval failed: {str(e)}")
            return []
    
    def _format_conversation_history(self, max_turns: int = 6) -> List[Dict[str, str]]:
        """Format conversation history, limit length"""
        # Keep recent dialogue turns
        recent_history = self.conversation_history[-max_turns:]
        formatted_history = []
        
        for msg in recent_history:
            # Truncate overly long message content
            content = msg["content"]
            if len(content) > 500:  # Limit single message length
                content = content[:500] + "..."
            
            formatted_history.append({
                "role": msg["role"], 
                "content": content
            })
        
        return formatted_history
    
    def generate_follow_up_question(self, current_topic: str) -> str:
        """Generate follow-up questions to continue dialogue"""
        # Truncate teaching context to avoid excessive length
        context_summary = self.teaching_context[:800] + "..." if len(self.teaching_context) > 800 else self.teaching_context
        
        follow_up_prompt = f"""Based on the teaching content and conversation history, generate a natural follow-up question to continue the teaching dialogue:

Teaching Content:
{context_summary}

Topic: {current_topic}
Conversation History: {self._get_recent_context()}

Please generate a question that can:
1. Guide the student to think more deeply about the teaching content
2. Check the level of understanding of key concepts
3. Provide an opportunity for practice based on the teaching material
4. Naturally transition to the next part of the teaching content
5. Encourage student engagement with the specific topics covered

Make sure the question is relevant to the teaching content and helps deepen understanding."""
        return self.llm.generate(follow_up_prompt)
    
    def _get_recent_context(self, max_length: int = 500) -> str:
        """Get recent conversation context"""
        recent_messages = self.conversation_history[-4:]  # Recent 4 messages
        context_parts = []
        
        for msg in recent_messages:
            role = "Student" if msg["role"] == "user" else "Teacher"
            content = msg["content"][:100] + "..." if len(msg["content"]) > 100 else msg["content"]
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def assess_student_understanding(self, student_response: str) -> Dict[str, Any]:
        """Assess student understanding level"""
        assessment_prompt = f"""Please assess the student's answer to the following question on a scale of 1-10 and provide specific feedback.

Student response: {student_response}

Please evaluate based on the following criteria:
1. Accuracy (1-10)
2. Completeness (1-10)
3. Depth of understanding (1-10)
4. Expression/Clarity (1-10)

Return the assessment result in the following JSON format:
{{
    "accuracy": score,
    "completeness": score,
    "depth": score,
    "expression": score,
    "overall_score": average_score,
    "feedback": "specific feedback",
    "suggestions": "suggestions for improvement"
}}"""
        try:
            response = self.llm.generate(assessment_prompt)
            # Try to parse JSON response
            import json
            return json.loads(response)
        except:
            # If parsing fails, return default assessment
            return {
                "accuracy": 5,
                "completeness": 5,
                "depth": 5,
                "expression": 5,
                "overall_score": 5,
                "feedback": "Further assessment needed",
                "suggestions": "Please provide more detailed answers"
            }
    
    def generate_teaching_summary(self) -> str:
        """Generate dialogue teaching summary"""
        summary_prompt = f"""Based on the following dialogue history, generate a teaching summary:

Dialogue History:
{self._get_recent_context(max_length=1000)}

Teaching Topic: {self.current_topic}

Please generate a summary including:
1. Main learning content
2. Student performance
3. Areas for improvement
4. Next learning suggestions"""
        return self.llm.generate(summary_prompt)
    
    def end_dialogue_session(self) -> Dict[str, Any]:
        """End dialogue session and return summary"""
        summary = self.generate_teaching_summary()
        
        session_data = {
            "topic": self.current_topic,
            "conversation_turns": len(self.conversation_history) // 2,  # Dialogue turns
            "summary": summary,
            "conversation_history": self.conversation_history,
            "end_time": time.time()
        }
        
        logger.info(f"📝 Dialogue session ended - {session_data['conversation_turns']} turns completed")
        return session_data
    
    def reset_session(self) -> None:
        """Reset dialogue session"""
        self.conversation_history = []
        self.teaching_context = ""
        self.current_topic = ""
        logger.info("🔄 Dialogue session reset")
