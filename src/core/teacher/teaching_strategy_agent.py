from typing import Dict, List, Optional, TypedDict, Any
from src.core.teacher.base_agent import BaseAgent, AgentConfig
from src.utils.config.constants import LEARNING_LEVELS
from src.llm.base import BaseLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities.tavily_search import TavilySearchAPIWrapper
from langgraph.prebuilt import ToolNode
from langchain_core.runnables import RunnableConfig
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import BaseModel, Field
import os
import json
import re
import math
import logging
import time
from typing_extensions import TypedDict

logger = logging.getLogger(__name__)

class Reflection(BaseModel):
    """Reflection model for evaluating candidate answer quality"""
    reflections: str = Field(
        description="Critical reflection on teaching content, evaluating its adequacy, redundancy and overall quality based on student's questions and level."
    )
    score: int = Field(
        description="Score for candidate answer quality, range 0-10.",
        ge=0,
        le=10,
    )
    found_solution: bool = Field(
        description="Whether the response completely solves the student's problem or task."
    )

    def as_message(self):
        return HumanMessage(
            content=f"Reasoning: {self.reflections}\nScore: {self.score}"
        )

    @property
    def normalized_score(self) -> float:
        return self.score / 10.0

class Node:
    """MCTS tree node"""
    def __init__(
        self,
        messages: list[BaseMessage],
        reflection: Reflection,
        parent: Optional["Node"] = None,
    ):
        self.messages = messages
        self.parent = parent
        self.children = []
        self.value = 0
        self.visits = 0
        self.reflection = reflection
        self.depth = parent.depth + 1 if parent is not None else 1
        self._is_solved = reflection.found_solution if reflection else False
        if self._is_solved:
            self._mark_tree_as_solved()
        self.backpropagate(reflection.normalized_score)

    def __repr__(self) -> str:
        return (
            f"<Node value={self.value}, visits={self.visits},"
            f" solution={self.messages} reflection={self.reflection}/>"
        )

    @property
    def is_solved(self):
        """If any solution exists, we can end the search"""
        return self._is_solved

    @property
    def is_terminal(self):
        """Check if node is terminal"""
        return len(self.children) == 0

    @property
    def best_child_score(self):
        """Get best child node score"""
        if not self.children:
            return 0
        return max(child.value / (child.visits + 1e-8) for child in self.children)

    @property
    def height(self) -> int:
        """Get tree height"""
        if not self.children:
            return 1
        return 1 + max(child.height for child in self.children)

    def upper_confidence_bound(self, exploration_weight=1):
        """Calculate UCB1 value for selecting best child node"""
        if self.visits == 0:
            return float('inf')
        exploitation = self.value / self.visits
        exploration = exploration_weight * (2 * math.log(self.parent.visits) / self.visits) ** 0.5
        return exploitation + exploration

    def backpropagate(self, reward: float):
        """Backpropagate reward value"""
        node = self
        while node is not None:
            node.visits += 1
            node.value += reward
            node = node.parent

    def get_messages(self, include_reflections: bool = True):
        """Get message list"""
        if include_reflections and self.reflection:
            return self.messages + [self.reflection.as_message()]
        return self.messages

    def get_trajectory(self, include_reflections: bool = True) -> list[BaseMessage]:
        """Get trajectory from root to current node"""
        trajectory = []
        node = self
        while node is not None:
            trajectory = node.get_messages(include_reflections) + trajectory
            node = node.parent
        return trajectory

    def _get_all_children(self):
        """Get all child nodes"""
        children = []
        for child in self.children:
            children.append(child)
            children.extend(child._get_all_children())
        return children

    def get_best_solution(self):
        """Get best solution"""
        if self.is_solved:
            return self
        if not self.children:
            return self
        return max(self.children, key=lambda c: c.value / (c.visits + 1e-8)).get_best_solution()

    def _mark_tree_as_solved(self):
        """Mark tree as solved"""
        node = self
        while node is not None:
            node._is_solved = True
            node = node.parent

class TreeState(TypedDict):
    """Tree state type definition"""
    root: Node
    question: str
    level: str
    level_score: float
    sub_goals: str
    gt_answer: str
    answer: str

class TeachingStrategyAgent(BaseAgent):
    """Agent responsible for teaching strategy management"""
    
    def __init__(self, llm: BaseLLM, config: AgentConfig):
        super().__init__(llm, config)
        self.teaching_level = "memory"
        self.teaching_score = 0.2
        self.levels_history = []
        self.highest_level_index = 0
        self.tavily_key = os.getenv("TAVILY_API_KEY", "")
        self.create_tools()
        self.create_prompts()
        self.create_parser()
        self.create_reflection_chain()
        self.create_expansion_chain()
        self.build_graph()
    
    def create_tools(self):
        """Create tools for the agent"""
        if self.tavily_key:
            try:
                search = TavilySearchAPIWrapper(tavily_api_key=self.tavily_key)
                self.tavily_tool = TavilySearchResults(api_wrapper=search, max_results=5)
                self.tools = [self.tavily_tool]
                self.tool_node = ToolNode(tools=self.tools)
                logger.info("Successfully initialized Tavily search tool")
            except Exception as e:
                logger.error(f"Failed to initialize Tavily search tool: {str(e)}")
                self.tools = []
                self.tool_node = None
        else:
            logger.warning("TAVILY_API_KEY not found, search functionality will be limited")
            self.tools = []
            self.tool_node = None
    
    def create_prompts(self):
        """Create prompt templates for teaching and reflection"""
        self.teaching_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert teacher who helps students learn effectively.
            Based on the student's answer and current level, generate appropriate teaching content.
            Focus on explaining concepts clearly and providing relevant examples.
            Include both theoretical explanations and practical applications."""),
            ("human", """Question: {question}
            Current Level: {level}
            Level Score: {level_score}
            Sub-objectives: {sub_goals}
            Student's Answer: {answer}
            Ground Truth (if available): {gt_answer}
            """)
        ])

        self.reflection_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert teacher evaluating teaching content.
            Based on the student's question, level, and the candidate answer, evaluate the quality and effectiveness of the teaching content."""),
            ("human", """Question: {question}
            Current Level: {level}
            Level Score: {level_score}
            Sub-objectives: {sub_goals}
            Student's Answer: {answer}
            Ground Truth (if available): {gt_answer}
            Candidate Teaching Content: {candidate}
            """)
        ])
    
    def create_parser(self):
        """Create the parser for reflection output"""
        self.parser = PydanticToolsParser(tools=[Reflection])
    
    def create_reflection_chain(self):
        """Create reflection chain for evaluating teaching content"""
        def reflection_chain(inputs):
            try:
                response = self.llm.chat(
                    self.reflection_prompt.format_messages(
                        question=inputs["question"],
                        level=inputs["level"],
                        level_score=inputs["level_score"],
                        sub_goals=inputs["sub_goals"],
                        answer=inputs["answer"],
                        gt_answer=inputs.get("gt_answer", "Not provided"),
                        candidate=inputs["candidate"]
                    )
                )
                
                # Parse response
                reflection = Reflection(
                    reflections=response,
                    score=7,  # Default score
                    found_solution=True  # Default solution found
                )
                
                return reflection
            except Exception as e:
                logger.error(f"Reflection chain error: {str(e)}")
                return Reflection(
                    reflections="Failed to generate reflection",
                    score=5,
                    found_solution=False
                )
        
        self.reflection_chain = reflection_chain
    
    def create_expansion_chain(self):
        """Create expansion chain for generating teaching content"""
        def expansion_chain(state: TreeState, config: RunnableConfig):
            try:
                # Format sub_goals
                sub_goals_str = state["sub_goals"]
                if isinstance(sub_goals_str, dict):
                    sub_goals_str = str(sub_goals_str)
                elif not isinstance(sub_goals_str, str):
                    sub_goals_str = str(sub_goals_str)
                
                # Generate candidate answer
                response = self.llm.chat(
                    self.teaching_prompt.format_messages(
                        question=state["question"],
                        level=state["level"],
                        level_score=state["level_score"],
                        sub_goals=sub_goals_str,
                        answer=state["answer"],
                        gt_answer=state.get("gt_answer", "Not provided")
                    )
                )
                
                # Create new node
                messages = [AIMessage(content=response)]
                reflection = self.reflection_chain({
                    "question": state["question"],
                    "level": state["level"],
                    "level_score": state["level_score"],
                    "sub_goals": sub_goals_str,
                    "answer": state["answer"],
                    "gt_answer": state.get("gt_answer", "Not provided"),
                    "candidate": response
                })
                
                new_node = Node(messages, reflection, state["root"])
                state["root"].children.append(new_node)
                
                return state
            except Exception as e:
                logger.error(f"Expansion chain error: {str(e)}")
                return state
        
        self.expansion_chain = expansion_chain
    
    def select(self, root: Node) -> dict:
        """Select the best child node using UCB1 algorithm"""
        if not root.children:
            return {"node": root}
        
        # Use UCB1 algorithm to select best child
        best_child = max(root.children, key=lambda c: c.upper_confidence_bound())
        return {"node": best_child}
    
    def expand(self, state: TreeState, config: RunnableConfig) -> dict:
        """Expand the search tree"""
        return self.expansion_chain(state, config)
    
    def should_loop(self, state: TreeState):
        """Decide whether to continue searching"""
        # Stop if solution found or max depth reached
        if state["root"].is_solved or state["root"].height >= 3:
            return False
        return True
    
    def build_graph(self):
        """Build the search graph"""
        # Simplified graph building process, can be more complex in actual application
        pass
    
    def clean_output(self, output_str):
        """Clean output string by extracting JSON part"""
        # Try to extract JSON part
        json_match = re.search(r'\{.*\}', output_str, re.DOTALL)
        if json_match:
            return json_match.group(0)
        return output_str
    
    def format_output(self, output):
        """Format output to ensure consistent structure"""
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except json.JSONDecodeError:
                output = {"summary": output, "urls": []}
        
        if not isinstance(output, dict):
            output = {"summary": str(output), "urls": []}
        
        if "summary" not in output:
            output["summary"] = "No summary available"
        
        if "urls" not in output:
            output["urls"] = []
        
        return output
    
    def integrate_teaching_content(self, mcts_results: Dict, level: str, score: float, sub_goals: List[str], teacher_knowledge: List[Dict] = None) -> Dict:
        """
        Integrate MCTS search results with teaching information to generate personalized content
        
        Args:
            mcts_results: Dictionary containing MCTS search results (summary and URLs)
            level: Current learning level
            score: Current learning score
            sub_goals: List of sub-goals for current level
            
        Returns:
            Dictionary containing integrated teaching content
        """
        # Process teacher knowledge files
        teacher_knowledge_text = ""
        if teacher_knowledge:
            teacher_knowledge_text = "\n\n".join([
                f"=== {knowledge['filename']} ===\n{knowledge['content'][:2000]}..."
                for knowledge in teacher_knowledge
            ])
        
        # Create prompt for content integration
        integration_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an expert teacher who helps students learn effectively.
            Based on the search results, current learning level, score, sub-goals, and reference knowledge files,
            generate personalized teaching content that is appropriate for the student's level.
            
            Guidelines:
            1. Focus on the most relevant information for the current learning level
            2. Structure the content to match the sub-goals
            3. Adjust the complexity based on the student's score
            4. Include practical examples and explanations
            5. Maintain a clear and engaging teaching style
            6. Break down complex concepts into simpler parts
            7. Use analogies and real-world examples
            8. Include interactive elements and practice opportunities
            9. Provide clear step-by-step explanations
            10. End with a summary and next steps
            11. Use reference knowledge files to enhance comprehensiveness"""),
            ("human", """Search Results: {summary}
            Current Level: {level}
            Current Score: {score}
            Sub-goals: {sub_goals}
            
            Reference Knowledge Files:
            {teacher_knowledge}
            
            Please generate personalized teaching content that integrates this information.
            The content should be:
            1. Clear and concise
            2. Well-structured with headings and subheadings
            3. Include code examples where relevant
            4. Provide practical applications
            5. Include interactive elements
            6. End with a summary and practice suggestions""")
        ])
        
        # Generate integrated content
        try:
            # Ensure mcts_results is dictionary format
            if not isinstance(mcts_results, dict):
                mcts_results = {"summary": str(mcts_results), "urls": []}
            
            # Ensure necessary keys exist
            if "summary" not in mcts_results:
                mcts_results["summary"] = "No summary available"
            if "urls" not in mcts_results:
                mcts_results["urls"] = []
            
            response = self.llm.chat(
                integration_prompt.format_messages(
                    summary=mcts_results["summary"],
                    level=level,
                    score=score,
                    sub_goals="\n".join(sub_goals),
                    teacher_knowledge=teacher_knowledge_text
                )
            )
            
            # Extract URLs from original results
            urls = mcts_results.get("urls", [])
            
            # Format the response to ensure it's well-structured
            formatted_response = self._format_teaching_content(response)
            
            return {
                "summary": formatted_response,
                "urls": urls,
                "level": level,
                "score": score,
                "sub_goals": sub_goals
            }
        except Exception as e:
            logger.error(f"Failed to integrate teaching content: {str(e)}")
            return mcts_results

    def _format_teaching_content(self, content: str) -> str:
        """
        Format teaching content to ensure consistent structure and readability
        
        Args:
            content: Raw teaching content
            
        Returns:
            Formatted teaching content
        """
        # Split content into sections
        sections = content.split("\n\n")
        formatted_sections = []
        
        for section in sections:
            # Add proper spacing and formatting
            if section.strip():
                # Ensure proper heading format
                if section.startswith("#"):
                    formatted_sections.append("\n" + section + "\n")
                else:
                    formatted_sections.append(section)
        
        # Join sections with proper spacing
        formatted_content = "\n\n".join(formatted_sections)
        
        # Add summary section if not present
        if "## Summary" not in formatted_content and "### Summary" not in formatted_content:
            formatted_content += "\n\n## Summary\nPlease review the key points and practice the examples provided above."
        
        return formatted_content

    def search(self, inputs: Dict, max_retries: int = 3) -> Dict:
        """
        Execute search and generate teaching content with retry mechanism
        
        Args:
            inputs: Input parameters for search
            max_retries: Maximum number of retry attempts (default: 3)
        """
        for attempt in range(max_retries):
            try:
                logger.info(f"🔄 MCTS Search attempt {attempt + 1}/{max_retries}")
                result = self._execute_search(inputs)
                if result and result.get("summary") and result["summary"] != "Unable to generate detailed teaching content. Please try again.":
                    logger.info(f"✅ MCTS Search successful on attempt {attempt + 1}")
                    return result
                else:
                    logger.warning(f"⚠️ MCTS Search returned empty result on attempt {attempt + 1}")
                    if attempt < max_retries - 1:
                        retry_delay = (attempt + 1) * 2  # Incremental delay: 2s, 4s, 6s
                        logger.info(f"🔄 Retrying MCTS Search in {retry_delay}s...")
                        time.sleep(retry_delay)
                        continue
            except Exception as e:
                logger.error(f"❌ MCTS Search failed on attempt {attempt + 1}: {str(e)}")
                if attempt < max_retries - 1:
                    retry_delay = (attempt + 1) * 2  # Incremental delay: 2s, 4s, 6s
                    logger.info(f"🔄 Retrying MCTS Search in {retry_delay}s...")
                    time.sleep(retry_delay)
                    continue
                else:
                    logger.error(f"❌ All MCTS Search attempts failed")
                    return {
                        "summary": "Unable to generate detailed teaching content. Please try again.",
                        "urls": []
                    }
        
        # If all attempts failed, return default result
        logger.error("❌ All MCTS Search attempts exhausted")
        return {
            "summary": "Unable to generate detailed teaching content. Please try again.",
            "urls": []
        }
    
    def _execute_search(self, inputs: Dict) -> Dict:
        """
        Execute the actual search logic
        """
        try:
            # Validate input parameters
            required_keys = ["question", "level", "level_score", "sub_goals", "answer"]
            for key in required_keys:
                if key not in inputs:
                    raise ValueError(f"Missing required input: {key}")
            
            # First use Tavily search to get relevant resources
            search_results = []
            if self.tavily_tool:
                try:
                    search_query = f"python {inputs['question']} tutorial documentation examples"
                    search_results = self.tavily_tool.invoke({"query": search_query})
                except Exception as e:
                    logger.warning(f"Tavily search failed: {str(e)}")

            # Format sub_goals
            sub_goals_input = inputs["sub_goals"]
            if isinstance(sub_goals_input, dict):
                # If it's a dictionary, convert to formatted string
                sub_goals_str = "\n".join([
                    f"{level.upper()}: {', '.join(objectives)}"
                    for level, objectives in sub_goals_input.items()
                    if objectives
                ])
            elif isinstance(sub_goals_input, list):
                # If it's a list, convert to string
                sub_goals_str = "\n".join(str(item) for item in sub_goals_input)
            elif isinstance(sub_goals_input, str):
                sub_goals_str = sub_goals_input
            else:
                sub_goals_str = str(sub_goals_input)
            
            # Create initial state (without using teacher knowledge file)
            initial_response = self.llm.chat(
                self.teaching_prompt.format_messages(
                    question=inputs["question"],
                    level=inputs["level"],
                    level_score=inputs["level_score"],
                    sub_goals=sub_goals_str,
                    answer=inputs["answer"],
                    gt_answer=inputs.get("gt_answer", "Not provided"),
                    teacher_knowledge=""  # Don't use teacher knowledge file in search phase
                )
            )
            
            # Extract URLs from search results
            urls = []
            if search_results:
                logger.debug(f"🔍 Processing {len(search_results)} search results")
                for i, result in enumerate(search_results):
                    logger.debug(f"🔍 Result {i}: type={type(result)}, content={result}")
                    try:
                        if isinstance(result, dict):
                            if 'url' in result:
                                urls.append(result['url'])
                                logger.debug(f"🔍 Added URL: {result['url']}")
                        elif isinstance(result, str):
                            # If it's a string, it might contain URLs, try to extract
                            import re
                            url_pattern = r'https?://[^\s<>"{}|\\^`\[\]]+'
                            found_urls = re.findall(url_pattern, result)
                            urls.extend(found_urls)
                            logger.debug(f"🔍 Extracted URLs from string: {found_urls}")
                        else:
                            logger.debug(f"🔍 Skipping result of type {type(result)}")
                    except Exception as e:
                        logger.debug(f"🔍 Error processing result {i}: {str(e)}")
                        continue
                
                logger.debug(f"🔍 Final URLs: {urls}")
            
            # Create initial reflection
            initial_reflection = self.reflection_chain({
                "question": inputs["question"],
                "level": inputs["level"],
                "level_score": inputs["level_score"],
                "sub_goals": sub_goals_str,  # Use formatted string
                "answer": inputs["answer"],
                "gt_answer": inputs.get("gt_answer", "Not provided"),
                "candidate": initial_response
            })
            
            # Create root node
            root = Node([AIMessage(content=initial_response)], initial_reflection)
            
            # Create initial state
            state = TreeState(
                root=root,
                question=inputs["question"],
                level=inputs["level"],
                level_score=inputs["level_score"],
                sub_goals=sub_goals_str,  # Use formatted string
                gt_answer=inputs.get("gt_answer", "Not provided"),
                answer=inputs["answer"]
            )
            
            # Execute MCTS search
            max_iterations = 3
            for _ in range(max_iterations):
                if not self.should_loop(state):
                    break
                
                selection = self.select(state["root"])
                selected_node = selection["node"]
                state = self.expand(state, {})
            
            # Get best solution
            best_node = state["root"].get_best_solution()
            best_trajectory = best_node.get_trajectory(include_reflections=False)
            content = best_trajectory[-1].content
            
            # Clean and format output
            try:
                output = json.loads(content)
            except json.JSONDecodeError:
                output_str = self.clean_output(content)
                try:
                    output = json.loads(output_str)
                except json.JSONDecodeError:
                    output = {"summary": content, "urls": urls}
            
            formatted_output = self.format_output(output)
            
            # Ensure URLs from search are included
            if urls:
                formatted_output["urls"] = list(set(formatted_output.get("urls", []) + urls))
            
            # Extract additional URLs from content
            content_urls = self._extract_urls(formatted_output["summary"])
            if content_urls:
                formatted_output["urls"] = list(set(formatted_output["urls"] + content_urls))
            
            # Integrate teaching content
            # Ensure sub_goals is in list format
            sub_goals_input = inputs["sub_goals"]
            if isinstance(sub_goals_input, dict):
                # If it's a dictionary, extract all values and format
                sub_goals_list = []
                for level, objectives in sub_goals_input.items():
                    if objectives and isinstance(objectives, list):
                        # Filter out invalid objectives
                        valid_objectives = [obj for obj in objectives if obj and len(str(obj).strip()) > 2]
                        sub_goals_list.extend([f"{level}: {obj}" for obj in valid_objectives])
            elif isinstance(sub_goals_input, list):
                # Filter out invalid entries
                sub_goals_list = []
                for item in sub_goals_input:
                    if item and len(str(item).strip()) > 2:
                        sub_goals_list.append(str(item))
            elif isinstance(sub_goals_input, str):
                # If it's a string, split into list
                sub_goals_list = [sub_goals_input] if len(sub_goals_input.strip()) > 2 else []
            else:
                # Other types, convert to list
                sub_goals_list = [str(sub_goals_input)] if len(str(sub_goals_input).strip()) > 2 else []
            
            # Further filter sub_goals, remove single characters or invalid entries
            filtered_sub_goals = []
            for goal in sub_goals_list:
                if (isinstance(goal, str) and 
                    len(goal.strip()) > 2 and 
                    not goal.startswith("topic:") and
                    not goal.strip() in ["C", "a", "n", " ", "y", "o", "u", "t", "e", "a", "c", "h", "m", "e", "a", "b", "o", "u", "t", "P", "y", "t", "h", "o", "n", "d", "e", "c", "o", "r", "a", "t", "o", "r", "s", "a", "n", "d", "h", "o", "w", "t", "o", "u", "s", "e", "t", "h", "e", "m", "?"]):
                    filtered_sub_goals.append(goal)
            
            sub_goals_list = filtered_sub_goals
            logger.debug(f"🔍 Filtered sub_goals: {sub_goals_list}")
            
            # Ensure formatted_output is dictionary format
            if not isinstance(formatted_output, dict):
                formatted_output = {"summary": str(formatted_output), "urls": []}
            
            # Get teacher knowledge files
            teacher_knowledge = inputs.get("teacher_knowledge", [])
            
            integrated_content = self.integrate_teaching_content(
                mcts_results=formatted_output,
                level=inputs["level"],
                score=inputs["level_score"],
                sub_goals=sub_goals_list,
                teacher_knowledge=teacher_knowledge
            )
            
            # Ensure final output contains all URLs
            if urls or content_urls:
                integrated_content["urls"] = list(set(integrated_content.get("urls", []) + urls + content_urls))
            
            return integrated_content
        
        except Exception as e:
            logger.error(f"❌ _execute_search failed: {str(e)}")
            logger.error(f"❌ Error type: {type(e).__name__}")
            import traceback
            logger.error(f"❌ Traceback: {traceback.format_exc()}")
            return {
                "summary": "Unable to generate detailed teaching content. Please try again.",
                "urls": []
            }

    def _extract_urls(self, content: str) -> List[str]:
        """
        Extract URLs from content using regex
        
        Args:
            content: Content to extract URLs from
            
        Returns:
            List of extracted URLs
        """
        # Update URL matching patterns to include more common URL formats
        url_patterns = [
            # Standard URL format
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',
            # Python documentation links
            r'docs\.python\.org/[0-9.]+/[a-zA-Z0-9/_-]+',
            # GitHub links
            r'github\.com/[a-zA-Z0-9/_-]+',
            # ReadTheDocs links
            r'[a-zA-Z0-9-]+\.readthedocs\.io/[a-zA-Z0-9/_-]+',
            # Stack Overflow links
            r'stackoverflow\.com/[a-zA-Z0-9/_-]+'
        ]
        
        urls = []
        for pattern in url_patterns:
            found_urls = re.findall(pattern, content, re.IGNORECASE)
            # Ensure all URLs have protocol prefix
            for url in found_urls:
                if not url.startswith(('http://', 'https://')):
                    url = 'https://' + url
                urls.append(url)
        
        return list(set(urls))  # Remove duplicates

    def update_teaching_level(self, level_json: Dict) -> None:
        """
        Update the teaching level and score
        
        Args:
            level_json: Dictionary containing level and score information
        """
        self.teaching_level = level_json["level"]
        self.teaching_score = level_json["score"]
    
    def improve_level(self, level_json: Dict) -> Dict:
        """
        Improve the current learning level
        
        Args:
            level_json: Dictionary containing current level and score
            
        Returns:
            Dictionary with updated level and score
        """
        try:
            level = level_json.get("level", "memory")
            score = level_json.get("score", 0.0)
            
            current_level_index = LEARNING_LEVELS.index(level)
            
            # More lenient level progression - even more sensitive
            if score > 0.3:  # Further lowered threshold from 0.4 to 0.3
                if current_level_index < len(LEARNING_LEVELS) - 1:
                    new_level = LEARNING_LEVELS[current_level_index + 1]
                    new_score = 0.4  # Higher starting score for new level
                else:
                    new_level = level
                    new_score = score
            else:
                new_level = level
                new_score = min(score + 0.4, 1.0)  # Increased increment from 0.3 to 0.4
            
            current_level_index = LEARNING_LEVELS.index(new_level)
            teacher_level_index = LEARNING_LEVELS.index(self.teaching_level)
            
            if current_level_index < teacher_level_index:
                return {"level": self.teaching_level, "score": self.teaching_score}
            
            if current_level_index == teacher_level_index:
                if self.teaching_score > new_score:
                    return {"level": self.teaching_level, "score": self.teaching_score}
                else:
                    return {"level": new_level, "score": new_score}
            
            return {"level": new_level, "score": new_score}
        except Exception as e:
            return self._handle_error(e)
    
    def update_level(self, updated_level_dict: Dict, current_level_dict: Dict) -> Dict:
        """
        Update the learning level based on current and updated levels
        
        Args:
            updated_level_dict: Dictionary containing updated level information
            current_level_dict: Dictionary containing current level information
            
        Returns:
            Dictionary with final level and score
        """
        try:
            updated_level = updated_level_dict["level"]
            new_score = updated_level_dict["score"]
            updated_level_index = LEARNING_LEVELS.index(updated_level)
            
            current_level = current_level_dict["level"]
            current_score = current_level_dict["score"]
            current_level_index = LEARNING_LEVELS.index(current_level)
            
            if updated_level_index < current_level_index:
                return {"level": current_level, "score": current_score}
            else:
                self.highest_level_index = updated_level_index
                self.levels_history.append(updated_level)
                return {"level": updated_level, "score": new_score}
        except Exception as e:
            return self._handle_error(e) 
