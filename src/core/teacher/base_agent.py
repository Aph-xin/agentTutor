from typing import Dict, Optional
from src.llm.base import BaseLLM
from dataclasses import dataclass

@dataclass
class AgentConfig:
    """Configuration for individual agents"""
    model: str
    api_key: str
    base_url: str
    temperature: float = 0.7
    max_tokens: Optional[int] = None

class BaseAgent:
    """Base class for all teaching agents"""
    
    def __init__(self, llm: BaseLLM, config: AgentConfig):
        """
        Initialize the base agent
        
        Args:
            llm: The language model instance
            config: Agent specific configuration
        """
        self.llm = llm
        self.config = config
        self.model = config.model
        self.api_key = config.api_key
        self.base_url = config.base_url
        self.temperature = config.temperature
        self.max_tokens = config.max_tokens
    
    def _handle_error(self, error: Exception) -> Dict:
        """
        Handle errors in agent operations
        
        Args:
            error: The exception that occurred
            
        Returns:
            Dict containing error information
        """
        return {
            "status": "error",
            "message": str(error),
            "type": type(error).__name__
        }
    
    def _validate_config(self) -> bool:
        """
        Validate the agent configuration
        
        Returns:
            bool indicating if configuration is valid
        """
        required_fields = ["model", "api_key", "base_url"]
        return all(getattr(self.config, field) for field in required_fields) 