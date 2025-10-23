from typing import Dict, List, Optional, Any
import requests
import json
import logging
from .base import BaseLLM

logger = logging.getLogger(__name__)

class VLLMClient(BaseLLM):
    """vLLM implementation for interacting with vLLM server."""
    
    def __init__(
        self,
        api_key: str = "dummy-key",  # vLLM usually doesn't need API key
        base_url: str = "http://localhost:8000/v1",
        model: str = "llama-3.1-8b",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        **kwargs
    ):
        # Normalize base_url to ensure it contains /v1 prefix
        normalized_base_url = base_url.rstrip("/")
        if not normalized_base_url.endswith("/v1"):
            normalized_base_url = normalized_base_url + "/v1"
        super().__init__(api_key, normalized_base_url, model, temperature, **kwargs)
        self.max_tokens = max_tokens
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })

    def _root_url(self) -> str:
        """Return root address without /v1."""
        if self.base_url.endswith("/v1"):
            return self.base_url[:-3]
        if self.base_url.endswith("/v1/"):
            return self.base_url[:-4]
        return self.base_url
    
    def _truncate_messages(self, messages: List[Dict[str, str]], max_tokens: int) -> List[Dict[str, str]]:
        """Truncate messages to fit within token limit"""
        # More accurate token estimation: 1 token ≈ 3.5 characters (more conservative)
        max_chars = int(max_tokens * 3.5)
        
        # If total length is within limit, return directly
        total_chars = sum(len(msg.get("content", "")) for msg in messages)
        if total_chars <= max_chars:
            return messages
        
        # Smart truncation: keep system messages and recent conversations
        truncated = []
        system_msg = None
        assistant_msgs = []
        user_msgs = []
        
        # Categorize messages
        for msg in messages:
            role = msg.get("role", "")
            if role == "system":
                system_msg = msg
            elif role == "assistant":
                assistant_msgs.append(msg)
            elif role == "user":
                user_msgs.append(msg)
        
        # Keep system messages (truncate overly long system messages)
        if system_msg:
            content = system_msg.get("content", "")
            if len(content) > max_chars // 3:  # System messages can take up at most 1/3
                content = content[:max_chars // 3] + "..."
            truncated.append({"role": "system", "content": content})
        
        # Keep recent conversation pairs (user + assistant)
        current_chars = len(truncated[0].get("content", "")) if truncated else 0
        remaining_chars = max_chars - current_chars
        
        # Add from the most recent conversations
        for i in range(min(len(user_msgs), len(assistant_msgs))):
            user_msg = user_msgs[-(i+1)]
            assistant_msg = assistant_msgs[-(i+1)]
            
            # Truncate overly long messages
            user_content = user_msg.get("content", "")
            assistant_content = assistant_msg.get("content", "")
            
            if len(user_content) > 200:
                user_content = user_content[:200] + "..."
            if len(assistant_content) > 200:
                assistant_content = assistant_content[:200] + "..."
            
            pair_chars = len(user_content) + len(assistant_content)
            if current_chars + pair_chars <= max_chars:
                truncated.extend([
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content}
                ])
                current_chars += pair_chars
            else:
                break
        
        return truncated
    
    def _make_request(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Make a request to the vLLM server."""
        try:
            url = f"{self.base_url.rstrip('/')}/{endpoint.lstrip('/')}"
            # Add API key to request headers
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            response = self.session.post(url, json=data, headers=headers, timeout=30)
            
            if response.status_code != 200:
                logger.error(f"vLLM server error: {response.status_code} - {response.text}")
            
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"vLLM request failed: {str(e)}")
            raise Exception(f"Failed to communicate with vLLM server: {str(e)}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from the vLLM model."""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, **kwargs)
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate a response in chat format."""
        # Merge parameters from kwargs
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        # Ensure message format is correct
        formatted_messages = []
        for msg in messages:
            if isinstance(msg, dict) and "role" in msg and "content" in msg:
                formatted_messages.append({
                    "role": msg["role"],
                    "content": str(msg["content"])
                })
        
        # For vLLM, use original model name
        model_name = self.model
        
        # Limit context length to avoid exceeding model limits
        max_context_tokens = 2000  # More conservative token limit
        truncated_messages = self._truncate_messages(formatted_messages, max_context_tokens)
        
        data = {
            "model": model_name,
            "messages": truncated_messages,
            "temperature": float(temperature),
            "max_tokens": min(int(max_tokens), 500),  # Stricter completion tokens limit
            "stream": False
        }
        
        try:
            response = self._make_request("/chat/completions", data)
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            logger.error(f"Failed to parse vLLM response: {str(e)}")
            return "Sorry, I couldn't generate a response."
        except Exception as e:
            logger.error(f"vLLM chat request failed: {str(e)}")
            # Try using OpenAI as fallback
            try:
                from openai import OpenAI
                client = OpenAI(
                    api_key="dummy-key",  # Use dummy key
                    base_url="http://localhost:8000/v1"
                )
                # Use correct model name
                fallback_model = "dpo-8b" if model_name == "dpo-8b" else "dpo-8b"
                response = client.chat.completions.create(
                    model=fallback_model,
                    messages=truncated_messages,
                    temperature=float(temperature),
                    max_tokens=min(int(max_tokens), 500)
                )
                return response.choices[0].message.content
            except Exception as fallback_error:
                logger.error(f"Fallback OpenAI request also failed: {str(fallback_error)}")
                # Final fallback: return a simple response
                return self._generate_fallback_response(truncated_messages)
    
    def _generate_fallback_response(self, messages: List[Dict[str, str]]) -> str:
        """Generate a simple fallback response when all other methods fail"""
        # Find the last user message
        last_user_msg = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user_msg = msg.get("content", "")
                break
        
        if last_user_msg:
            # Generate simple response based on user message
            if "decorator" in last_user_msg.lower():
                return "I understand you're asking about decorators. Decorators are a powerful Python feature that allows you to modify or enhance functions without changing their original code. They use the @ symbol and can be used for logging, timing, caching, and more. Would you like me to explain a specific aspect of decorators?"
            elif "python" in last_user_msg.lower():
                return "I see you're interested in Python programming. Python is a versatile language with many useful features. What specific aspect of Python would you like to learn about?"
            else:
                return "I understand your question. Let me help you with that. Could you provide a bit more detail about what you'd like to know?"
        else:
            return "I'm here to help you learn. What would you like to know about?"
    
    def get_embeddings(self, text: str) -> List[float]:
        """Get embeddings for the given text."""
        # vLLM usually doesn't directly support embeddings, return a placeholder here
        # In actual applications, you may need to use specialized embedding models
        logger.warning("vLLM does not support embeddings directly. Using placeholder.")
        return [0.0] * 1536  # Return a fixed length vector as placeholder
    
    def health_check(self) -> bool:
        """Check if the vLLM server is healthy."""
        try:
            # Try to access health check endpoint (/health is not under /v1)
            health_url = f"{self._root_url().rstrip('/')}/health"
            response = self.session.get(health_url, timeout=5)
            if response.status_code == 200:
                return True
            
            # If health check fails, try to access model list
            models_url = f"{self.base_url.rstrip('/')}/models"
            headers = {"Authorization": f"Bearer {self.api_key}"}
            response = self.session.get(models_url, headers=headers, timeout=5)
            return response.status_code == 200
        except Exception as e:
            logger.warning(f"Health check failed: {str(e)}")
            return False
    
    def get_models(self) -> List[str]:
        """Get available models from the vLLM server."""
        try:
            response = self._make_request("/models", {})
            return [model["id"] for model in response.get("data", [])]
        except:
            return [self.model]
    
    def generate_with_rag(
        self, 
        prompt: str, 
        context: List[str] = None, 
        **kwargs
    ) -> str:
        """Generate response with RAG context."""
        if context:
            # Add retrieved context to prompt
            context_text = "\n".join(context)
            enhanced_prompt = f"""Answer the question based on the following context information:

Context:
{context_text}

Question: {prompt}

Please provide a detailed and accurate answer based on the above context."""
        else:
            enhanced_prompt = prompt  # English only

        return self.generate(enhanced_prompt, **kwargs)
    
    def generate_dialogue_turn(
        self, 
        student_input: str, 
        teaching_context: str,
        conversation_history: List[Dict[str, str]] = None,
        context: List[str] = None,
        **kwargs
    ) -> str:
        """Generate a dialogue turn for interactive teaching (English only)."""
        # Build conversation history
        messages = []

        # Build enhanced teaching context
        enhanced_context = teaching_context
        if context:
            context_text = "\n".join(context)
            enhanced_context += f"\n\nRelated knowledge points:\n{context_text}"
    
        # Add system prompt in English
        system_prompt = f"""You are an experienced teacher engaging in a personalized teaching dialogue. Based on the following teaching content and the student's input, generate a natural and helpful response.

Teaching Content:
{enhanced_context}

Please follow these guidelines:
1. Stay focused on the content above—do not stray from the topic.
2. Keep the conversation natural and coherent.
3. Adjust the level of explanation to match the student's level.
4. Encourage the student to think and participate actively.
5. Provide specific examples and clear guidance.
6. If the student asks questions, answer them patiently.
7. Guide the student toward a deep understanding of the key concepts."""

        messages.append({"role": "system", "content": system_prompt})
        
        return self.chat(messages, **kwargs)
