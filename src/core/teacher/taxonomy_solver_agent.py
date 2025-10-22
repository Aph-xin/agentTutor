from typing import Dict
from langchain_core.prompts import ChatPromptTemplate
from src.core.teacher.base_agent import BaseAgent, AgentConfig
import json

class TaxonomySolverAgent(BaseAgent):
    """Agent responsible for decomposing problems into sub-goals based on Bloom's Taxonomy"""
    
    def __init__(self, llm, config: AgentConfig):
        super().__init__(llm, config)
        self.base_prompt = """You are an expert in Bloom's Taxonomy who helps decompose learning objectives.
Given a learning topic or question, break it down into sub-objectives based on the following cognitive levels:

1. Memory (Remembering basic facts and concepts)
   - Recall key terms, definitions, and basic facts
   - List important concepts and principles
   - Identify fundamental components and elements

2. Comprehension (Understanding and explaining ideas)
   - Explain concepts in your own words
   - Describe relationships between ideas
   - Summarize main points and principles

3. Application (Using information in new situations)
   - Apply concepts to solve problems
   - Use principles in practical scenarios
   - Implement solutions in real-world contexts

4. Analysis (Drawing connections and relationships)
   - Break down complex ideas into parts
   - Examine relationships between components
   - Identify patterns and underlying principles

5. Evaluation (Justifying decisions and positions)
   - Assess the validity of ideas
   - Compare different approaches
   - Make informed judgments based on criteria

6. Creation (Creating new or original work)
   - Design new solutions or approaches
   - Combine elements in novel ways
   - Generate original ideas and applications

For each level, provide specific, measurable learning objectives that will help the student master the topic.
Format your response as a JSON object with the following structure:
{{
    "memory": ["Specific memory level objective 1", "Specific memory level objective 2"],
    "comprehension": ["Specific comprehension level objective 1", "Specific comprehension level objective 2"],
    "application": ["Specific application level objective 1", "Specific application level objective 2"],
    "analysis": ["Specific analysis level objective 1", "Specific analysis level objective 2"],
    "evaluation": ["Specific evaluation level objective 1", "Specific evaluation level objective 2"],
    "creation": ["Specific creation level objective 1", "Specific creation level objective 2"]
}}

Question: {question}"""
        
        self.prompts = {
            "normal": self.base_prompt,
            "human_eval": self.base_prompt + "\nFocus on coding skills and implementation details. Include specific programming concepts, best practices, and technical requirements.",
            "mathdial": self.base_prompt + "\nFocus on mathematical concepts, problem-solving strategies, and numerical reasoning. Include specific mathematical principles and techniques."
        }
    
    def decompose_problem(self, question: str, question_type: str = "normal") -> Dict:
        """
        Decompose a problem into sub-goals based on Bloom's Taxonomy
        
        Args:
            question: The question or topic to decompose
            question_type: Type of question
            
        Returns:
            Dictionary containing decomposed objectives
        """
        prompt = ChatPromptTemplate.from_template(
            self.prompts.get(question_type, self.prompts["normal"])
        )
            
        response = self.llm.chat(prompt.format_messages(question=question))
            
        try:
            result = json.loads(response)
            result["topic"] = question
            # print(result)
            return result
        except json.JSONDecodeError:
            print("error")
                # Return a basic structure if JSON parsing fails
            return {
                "topic": question,
                "memory": ["Basic concepts"],
                "comprehension": ["Understanding concepts"],
                "application": ["Applying concepts"],
                "analysis": ["Analyzing concepts"],
                "evaluation": ["Evaluating concepts"],
                "creation": ["Creating solutions"]
            }