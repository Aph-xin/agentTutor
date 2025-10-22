from typing import Dict, List, Optional, Any
import time
import logging

logger = logging.getLogger(__name__)

class DialogueSession:
    """管理教师和学生之间的对话会话状态"""
    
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
        
        logger.info(f"🎯 创建对话会话: {self.session_id} - 主题: {topic}")
    
    def add_turn(self, teacher_message: str, student_response: str, teacher_response: str) -> Dict:
        """添加一轮对话"""
        self.current_turn += 1
        turn_data = {
            "turn": self.current_turn,
            "teacher_message": teacher_message,
            "student_response": student_response,
            "teacher_response": teacher_response,
            "timestamp": time.time(),
            "turn_duration": 0  # 可以后续计算
        }
        self.turns.append(turn_data)
        
        logger.info(f"📝 添加第 {self.current_turn} 轮对话")
        return turn_data
    
    def get_conversation_history(self, max_turns: int = None) -> List[Dict]:
        """获取对话历史"""
        if max_turns:
            return self.turns[-max_turns:]
        return self.turns.copy()
    
    def get_teacher_context(self) -> Dict:
        """获取教师上下文"""
        return self.teacher_context.copy()
    
    def get_student_context(self) -> Dict:
        """获取学生上下文"""
        return self.student_context.copy()
    
    def update_teacher_context(self, context: Dict) -> None:
        """更新教师上下文"""
        self.teacher_context.update(context)
        logger.debug("🔄 更新教师上下文")
    
    def update_student_context(self, context: Dict) -> None:
        """更新学生上下文"""
        self.student_context.update(context)
        logger.debug("🔄 更新学生上下文")
    
    def pause_session(self) -> None:
        """暂停会话"""
        self.status = "paused"
        logger.info(f"⏸️ 暂停对话会话: {self.session_id}")
    
    def resume_session(self) -> None:
        """恢复会话"""
        self.status = "active"
        logger.info(f"▶️ 恢复对话会话: {self.session_id}")
    
    def end_session(self) -> Dict:
        """结束会话并返回总结"""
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
        
        logger.info(f"🏁 结束对话会话: {self.session_id} - 共 {self.current_turn} 轮，持续 {duration:.2f} 秒")
        return session_summary
    
    def get_session_stats(self) -> Dict:
        """获取会话统计信息"""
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
        """判断是否应该继续对话"""
        # 检查是否达到最大轮次
        if self.current_turn >= max_turns:
            return False
        
        # 检查学生是否明确表示完全理解并满意
        strong_end_indicators = [
            "完全明白了", "完全理解了", "非常清楚", "完全掌握", "完全懂了",
            "perfect", "completely understand", "totally clear", "got it all",
            "no more questions", "all clear", "fully understand"
        ]
        if any(indicator in student_response.lower() for indicator in strong_end_indicators):
            return False
        
        # 检查学生是否表示困惑或需要帮助
        help_indicators = [
            "不明白", "不懂", "困惑", "不清楚", "不会", "don't understand",
            "confused", "help", "帮助", "解释", "说明", "more", "详细",
            "not sure", "explain", "clarify", "need help", "unsure", "explanation"
        ]
        if any(indicator in student_response.lower() for indicator in help_indicators):
            return True
        
        # 检查是否还有教学内容需要覆盖
        # 如果当前轮次少于最大轮次的一半，继续对话以确保完整教学
        if self.current_turn < max_turns // 2:
            return True
        
        # 检查学生是否只是简单确认，需要更多深入讨论
        simple_confirmations = ["好的", "ok", "yes", "嗯", "对", "got it", "understand", "clear"]
        if any(indicator in student_response.lower() for indicator in simple_confirmations):
            return True
        
        # 默认继续对话以确保完整教学
        return True
    
    def get_recent_context(self, max_turns: int = 3) -> str:
        """获取最近的对话上下文"""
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
        """导出会话数据"""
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
