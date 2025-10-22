from typing import Dict, List, Optional, Any
from src.core.teacher.base_agent import BaseAgent, AgentConfig
from src.llm.vllm import VLLMClient
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.core.teacher.dialogue_session import DialogueSession
import logging
import time

logger = logging.getLogger(__name__)

class DialogueAgent(BaseAgent):
    """对话代理，负责处理交互式教学对话"""
    
    def __init__(self, llm: VLLMClient, config: AgentConfig, knowledge_base: Optional[KnowledgeBase] = None):
        super().__init__(llm, config)
        self.knowledge_base = knowledge_base
        self.conversation_history = []
        self.teaching_context = ""
        self.current_topic = ""
        self.current_session = None
        
    def start_dialogue_session(self, teaching_context: str, topic: str) -> None:
        """开始新的对话会话"""
        self.teaching_context = teaching_context
        self.current_topic = topic
        self.conversation_history = []
        
        # 创建新的对话会话
        self.current_session = DialogueSession(topic, teaching_context)
        
        # 初始化对话
        initial_message = self._generate_initial_dialogue_message()
        self.conversation_history.append({
            "role": "assistant", 
            "content": initial_message,
            "timestamp": time.time()
        })
        
        logger.info(f"🎯 开始对话会话 - 主题: {topic}")
        logger.info(f"📚 教学上下文: {teaching_context[:100]}...")
    
    def _generate_initial_dialogue_message(self) -> str:
        """生成初始对话消息"""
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
        """处理学生输入并生成回应"""
        # 如果启用RAG，检索相关上下文
        rag_context = []
        if use_rag and self.knowledge_base:
            rag_context = self._retrieve_relevant_context(student_input)
            if rag_context:
                logger.info(f"🔍 检索到 {len(rag_context)} 条相关上下文")
        
        # 生成对话回应
        response = self.llm.generate_dialogue_turn(
            student_input=student_input,
            teaching_context=self.teaching_context,
            conversation_history=self._format_conversation_history(),
            context=rag_context
        )
        
        # 记录对话历史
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
        
        # 简化教师回应日志
        response_preview = response[:80] + "..." if len(response) > 80 else response
        logger.info(f"🤖 教师回应: {response_preview}")
        return response
    
    def conduct_dialogue_with_student(self, student, max_turns: int = 3, use_rag: bool = True) -> Dict:
        """与Student对象进行多轮对话"""
        logger.info(f"🗣️ 开始多轮对话 (最多 {max_turns} 轮)")
        
        # 确保学生有活跃的对话会话
        if not student.current_dialogue_session:
            student.start_dialogue_session(self.current_topic, self.teaching_context)
        
        # 确保教师有活跃的对话会话
        if not self.current_session:
            self.start_dialogue_session(self.teaching_context, self.current_topic)
        
        dialogue_turns = []
        
        for turn in range(1, max_turns + 1):
            # 教师生成消息
            if turn == 1:
                # 第一轮使用初始对话消息
                teacher_message = self.conversation_history[-1]["content"] if self.conversation_history else self._generate_initial_dialogue_message()
            else:
                # 后续轮次生成后续问题
                teacher_message = self.generate_follow_up_question(self.current_topic)
            
            # 学生回应
            student_response = student.respond_to_teacher(teacher_message, use_knowledge=use_rag)
            
            # 教师处理学生回应
            teacher_response = self.process_student_input(student_response, use_rag=use_rag)
            
            # 记录本轮对话到会话管理
            turn_record = self.current_session.add_turn(
                teacher_message, student_response, teacher_response
            )
            dialogue_turns.append(turn_record)
            
            # 使用会话管理判断是否应该继续对话
            if not self.current_session.should_continue_dialogue(student_response, max_turns):
                logger.info(f"🛑 对话在第 {turn} 轮结束")
                break
        
        # 生成对话总结
        dialogue_summary = self._generate_dialogue_summary(dialogue_turns)
        
        # 结束会话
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
        """判断是否应该结束对话"""
        # 简单的结束条件，可以根据需要扩展
        if current_turn >= max_turns:
            return True
        
        # 检查学生是否表示理解或满意
        end_indicators = ["明白了", "理解了", "谢谢", "好的", "清楚了", "got it", "understand", "clear"]
        if any(indicator in student_response.lower() for indicator in end_indicators):
            return True
        
        return False
    
    def _generate_dialogue_summary(self, dialogue_turns: List[Dict]) -> str:
        """生成对话总结"""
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
        """格式化对话轮次"""
        formatted_turns = []
        for turn in dialogue_turns:
            formatted_turns.append(f"轮次 {turn['turn']}:")
            formatted_turns.append(f"教师: {turn['teacher_message']}")
            formatted_turns.append(f"学生: {turn['student_response']}")
            formatted_turns.append(f"教师回应: {turn['teacher_response']}")
            formatted_turns.append("---")
        
        return "\n".join(formatted_turns)
    
    def _retrieve_relevant_context(self, query: str, top_k: int = 3) -> List[str]:
        """从知识库检索相关上下文"""
        if not self.knowledge_base:
            return []
        
        try:
            # 使用知识库检索相关文档
            documents = self.knowledge_base.similarity_search(query, k=top_k)
            return [doc.page_content for doc in documents]
        except Exception as e:
            logger.warning(f"RAG检索失败: {str(e)}")
            return []
    
    def _format_conversation_history(self, max_turns: int = 6) -> List[Dict[str, str]]:
        """格式化对话历史，限制长度"""
        # 保留最近的对话轮次
        recent_history = self.conversation_history[-max_turns:]
        formatted_history = []
        
        for msg in recent_history:
            # 截断过长的消息内容
            content = msg["content"]
            if len(content) > 500:  # 限制单条消息长度
                content = content[:500] + "..."
            
            formatted_history.append({
                "role": msg["role"], 
                "content": content
            })
        
        return formatted_history
    
    def generate_follow_up_question(self, current_topic: str) -> str:
        """生成后续问题来继续对话"""
        # 截断教学上下文以避免过长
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
        """获取最近的对话上下文"""
        recent_messages = self.conversation_history[-4:]  # 最近4条消息
        context_parts = []
        
        for msg in recent_messages:
            role = "学生" if msg["role"] == "user" else "教师"
            content = msg["content"][:100] + "..." if len(msg["content"]) > 100 else msg["content"]
            context_parts.append(f"{role}: {content}")
        
        return "\n".join(context_parts)
    
    def assess_student_understanding(self, student_response: str) -> Dict[str, Any]:
        """评估学生的理解程度"""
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
            # 尝试解析JSON响应
            import json
            return json.loads(response)
        except:
            # 如果解析失败，返回默认评估
            return {
                "accuracy": 5,
                "completeness": 5,
                "depth": 5,
                "expression": 5,
                "overall_score": 5,
                "feedback": "需要进一步评估",
                "suggestions": "请提供更详细的回答"
            }
    
    def generate_teaching_summary(self) -> str:
        """生成对话教学总结"""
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
        """结束对话会话并返回总结"""
        summary = self.generate_teaching_summary()
        
        session_data = {
            "topic": self.current_topic,
            "conversation_turns": len(self.conversation_history) // 2,  # 对话轮次
            "summary": summary,
            "conversation_history": self.conversation_history,
            "end_time": time.time()
        }
        
        logger.info(f"📝 对话会话结束 - 共 {session_data['conversation_turns']} 轮对话")
        return session_data
    
    def reset_session(self) -> None:
        """重置对话会话"""
        self.conversation_history = []
        self.teaching_context = ""
        self.current_topic = ""
        logger.info("🔄 对话会话已重置")
