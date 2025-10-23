from typing import Dict, List, Optional, Any
import time
import logging

logger = logging.getLogger(__name__)

class DialogueSession:
    """Manage dialogue session state between teacher and student"""
    
    def __init__(self, topic: str, teaching_context: str = ""):
        self.topic = topic
        self.teaching_context = teaching_context
        self.start_time = time.time()
        self.turns = []
        self.current_turn = 0
        self.session_id = f"session_{int(time.time())}"
        self.status = "active"  # active, paused, ended
        self.teacher_context = {}
        self.student_context = {}
        
        logger.info(f"🎯 Created dialogue session: {self.session_id} - Topic: {topic}")
    
    def add_turn(self, teacher_message: str, student_response: str, teacher_response: str) -> Dict:
        """Add a dialogue turn"""
        self.current_turn += 1
        turn_data = {
            "turn": self.current_turn,
            "teacher_message": teacher_message,
            "student_response": student_response,
            "teacher_response": teacher_response,
            "timestamp": time.time(),
            "turn_duration": 0  # Can be calculated later
        }
        self.turns.append(turn_data)
        
        logger.info(f"📝 Added turn {self.current_turn}")
        return turn_data
    
    def get_conversation_history(self, max_turns: int = None) -> List[Dict]:
        """Get conversation history"""
        if max_turns:
            return self.turns[-max_turns:]
        return self.turns.copy()
    
    def get_teacher_context(self) -> Dict:
        """Get teacher context"""
        return self.teacher_context.copy()
    
    def get_student_context(self) -> Dict:
        """Get student context"""
        return self.student_context.copy()
    
    def update_teacher_context(self, context: Dict) -> None:
        """Update teacher context"""
        self.teacher_context.update(context)
        logger.debug("🔄 Updated teacher context")
    
    def update_student_context(self, context: Dict) -> None:
        """Update student context"""
        self.student_context.update(context)
        logger.debug("🔄 Updated student context")
    
    def pause_session(self) -> None:
        """Pause session"""
        self.status = "paused"
        logger.info(f"⏸️ Paused dialogue session: {self.session_id}")
    
    def resume_session(self) -> None:
        """Resume session"""
        self.status = "active"
        logger.info(f"▶️ Resumed dialogue session: {self.session_id}")
    
    def end_session(self) -> Dict:
        """End session and return summary"""
        self.status = "ended"
        end_time = time.time()
        duration = end_time - self.start_time
        
        session_summary = {
            "session_id": self.session_id,
            "topic": self.topic,
            "teaching_context": self.teaching_context,
            "turns_completed": self.current_turn,
            "duration": duration,
            "start_time": self.start_time,
            "end_time": end_time,
            "status": self.status,
            "conversation_history": self.turns,
            "teacher_context": self.teacher_context,
            "student_context": self.student_context
        }
        
        logger.info(f"🏁 Dialogue session ended: {self.session_id} - {self.current_turn} turns, duration {duration:.2f} seconds")
        return session_summary
    
    def get_session_stats(self) -> Dict:
        """Get session statistics"""
        return {
            "session_id": self.session_id,
            "topic": self.topic,
            "turns_completed": self.current_turn,
            "duration": time.time() - self.start_time,
            "status": self.status,
            "teacher_context_keys": list(self.teacher_context.keys()),
            "student_context_keys": list(self.student_context.keys())
        }
    
    def should_continue_dialogue(self, student_response: str, max_turns: int) -> bool:
        """Determine if dialogue should continue"""
        # Check if maximum turns reached
        if self.current_turn >= max_turns:
            return False
        
        # Check if student clearly indicates complete understanding and satisfaction
        strong_end_indicators = [
            "completely understand", "totally clear", "perfect", "got it all",
            "no more questions", "all clear", "fully understand", "completely clear"
        ]
        if any(indicator in student_response.lower() for indicator in strong_end_indicators):
            return False
        
        # Check if student indicates confusion or needs help
        help_indicators = [
            "don't understand", "confused", "help", "explain", "clarify", 
            "not sure", "need help", "unsure", "more explanation", "detailed"
        ]
        if any(indicator in student_response.lower() for indicator in help_indicators):
            return True
        
        # Check if there's still teaching content to cover
        # If current turn is less than half of max turns, continue dialogue to ensure complete teaching
        if self.current_turn < max_turns // 2:
            return True
        
        # Check if student only gives simple confirmation, needs more in-depth discussion
        simple_confirmations = ["ok", "yes", "got it", "understand", "clear", "good"]
        if any(indicator in student_response.lower() for indicator in simple_confirmations):
            return True
        
        # Default to continue dialogue to ensure complete teaching
        return True
    
    def get_recent_context(self, max_turns: int = 3) -> str:
        """Get recent conversation context"""
        recent_turns = self.get_conversation_history(max_turns)
        context_parts = []
        
        for turn in recent_turns:
            context_parts.append(f"Turn {turn['turn']}:")
            context_parts.append(f"Teacher: {turn['teacher_message'][:100]}...")
            context_parts.append(f"Student: {turn['student_response'][:100]}...")
            context_parts.append(f"Teacher Reply: {turn['teacher_response'][:100]}...")
            context_parts.append("---")
        
        return "\n".join(context_parts)
    
    def export_session_data(self) -> Dict:
        """Export session data"""
        return {
            "session_id": self.session_id,
            "topic": self.topic,
            "teaching_context": self.teaching_context,
            "start_time": self.start_time,
            "end_time": time.time() if self.status == "ended" else None,
            "status": self.status,
            "turns": self.turns,
            "teacher_context": self.teacher_context,
            "student_context": self.student_context
        }
