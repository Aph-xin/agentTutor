from typing import Dict, List, Literal
from langchain_core.prompts import ChatPromptTemplate
from src.llm.base import BaseLLM
from src.interfaces.student import IResponseGenerator
from src.core.student.knowledge_retriever import KnowledgeRetriever

class ResponseGenerator(IResponseGenerator):
    """Implementation of response generation."""
    
    def __init__(
        self,
        llm: BaseLLM,
        knowledge_retriever: KnowledgeRetriever
    ):
        self.llm = llm
        self.knowledge_retriever = knowledge_retriever
    
    def answer_directly(self, question: str) -> str:
        """Generate a direct answer to a question."""
        retrieved_docs = self.knowledge_retriever.search(question)
        context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        
        system_prompt = '''
            You are a curious and intelligent student who uses your stored knowledge base (your "brain") to solve CODE problems.
            You have retrieved the following context from your brain: "{context}"    
                        
            Now, carefully analyze the coding question: "{question}". The function signature, description, and examples are provided.
            You should complete the full code.
            Internally, think step-by-step based on your knowledge, but do not reveal your internal reasoning.
            Produce a complete and correct code solution based solely on the context you have retrieved.
            Your final answer must contain only the complete code implementation with no additional text.
            Remember: You must only use the information stored in your knowledge base and your basic knowledge of writing Python/C++ code. Do not invent any new details.
            Finally give me the full code as string. Which means without the ```python or other similiar text.
        '''
        
        response = self.llm.chat([
            {"role": "system", "content": system_prompt.format(context=context, question=question)},
            {"role": "human", "content": question}
        ])
        
        return response
    
    def grade_knowledge(self, state: Dict) -> Literal["generate", "question", "learn"]:
        """Grade the knowledge relevance."""
        retrieved_docs = state.get("retrieved_docs", [])
        if not retrieved_docs:
            return "learn"
        
        context = "\n\n".join(doc.page_content for doc in retrieved_docs)
        question = state.get("questions", [])[-1] if state.get("questions") else ""
        
        system_prompt = '''
            You are a knowledge evaluator. Based on the retrieved context and the question,
            determine if the context is relevant and sufficient to answer the question.
            Return "generate" if the context is sufficient,
            "question" if more clarification is needed,
            or "learn" if the context is insufficient.
        '''
        
        response = self.llm.chat([
            {"role": "system", "content": system_prompt},
            {"role": "human", "content": f"Context: {context}\nQuestion: {question}"}
        ])
        
        if "generate" in response.lower():
            return "generate"
        elif "question" in response.lower():
            return "question"
        else:
            return "learn"
    
    def brain_agent(self, state: Dict) -> Dict:
        """Process the student's brain state."""
        messages = state.get("messages", [])
        mode = state.get("mode", "generate")
        
        if messages:
            last_message = messages[-1][1] if messages[-1] else ""
            
            if mode == "learn":
                # Learning mode: Add new content to knowledge base
                from langchain_core.documents import Document
                new_doc = Document(
                    page_content=last_message,
                    metadata={"source": "teaching_session", "timestamp": state.get("timestamp", "")}
                )
                self.knowledge_retriever.add_documents([new_doc])
                state["learned_content"] = last_message
            else:
                # Generate mode: Retrieve relevant knowledge
                retrieved_docs = self.knowledge_retriever.search(last_message)
                state["retrieved_docs"] = retrieved_docs
                
        return state 