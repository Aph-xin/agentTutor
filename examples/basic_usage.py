from src.llm.openai import OpenAILLM
from src.core.teacher.teacher import Teacher
from src.core.student.student import Student
from src.core.student.student_profile import StudentProfile
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.utils.config.config import (
    LLMConfig,
    VectorStoreConfig,
    TeachingConfig
)
from src.utils.config.agent_config import load_agent_config

def main():
    # Load agent configuration
    agent_config = load_agent_config()
    
    # Initialize configurations
    vector_store_config = VectorStoreConfig(
        persist_directory="./data/chroma_db",
        collection_name="rag-chroma"
    )
    
    teaching_config = TeachingConfig(
        level="memory",
        score=0.2,
        question_type="normal"
    )
    
    # Initialize Teacher with agent configurations
    teacher = Teacher(
        config=agent_config["agents"],
        teaching_config=teaching_config
    )
    
    # Initialize Knowledge Base
    knowledge_base = KnowledgeBase(
        txt_file="./data/knowledge/student_init.txt",
        vector_store_config=vector_store_config
    )
    knowledge_base.load_documents()
    
    # Create student profile
    student_profile = StudentProfile(
        initial_level="memory",
        initial_score=0.2,
        teaching_style="medium",
        question_frequency="medium",
        interaction_mode="interactive"
    )
    
    # Initialize Student
    student = Student(
        llm=teacher.agents["question_generator"].llm,  # Use LLM instance from teacher
        api_key=agent_config["agents"]["question_generator"]["api_key"],
        base_url=agent_config["agents"]["question_generator"]["base_url"],
        vector_store_config=vector_store_config,
        teaching_config=teaching_config,
        teaching_style=student_profile.teaching_style,
        question_frequency=student_profile.question_frequency,
        interaction_mode=student_profile.interaction_mode
    )
    
    # Decompose question
    question = "Can you teach me about Python decorators?"
    sub_goals = teacher.decompose(question)
    
    # Generate question
    generated_question = teacher.generate_question(
        sub_objectives=sub_goals,
        level="memory",
        score=0.2,
        task="Write a function to calculate factorial",
        question_type="normal",
        student_profile=student.profile.to_dict()
    )
    
    print("\nGenerated question:", generated_question)
    
    # Student answers question
    answer = student.answer_directly(generated_question)
    print("\nStudent's answer:", answer)
    
    # Teacher evaluates answer
    evaluation = teacher.evaluate_level(
        sub_objectives=sub_goals,
        question=generated_question,
        student_answer=answer,
        improved_level="memory",
        improved_score=0.3,
        previous_level=student.profile.level,
        previous_score=student.profile.score,
        question_type="normal",
        student_profile=student.profile.to_dict()
    )
    
    print("\nEvaluation result:", evaluation)

if __name__ == "__main__":
    main() 