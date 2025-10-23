from typing import Dict, List, Optional
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from .base import BaseLLM
import os
import logging

# Disable httpx and requests logging
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("requests").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)

class OpenAILLM(BaseLLM):
    """OpenAI implementation of the LLM interface."""
    
    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        proxy: Optional[str] = None,
        **kwargs
    ):
        super().__init__(api_key, base_url, model, temperature, **kwargs)
        
        # Set proxy environment variables
        if proxy:
            os.environ["HTTPS_PROXY"] = proxy
            os.environ["HTTP_PROXY"] = proxy
        
        self.chat_model = ChatOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            model=self.model,
            temperature=self.temperature,
            **self.kwargs
        )
        self.embeddings_model = OpenAIEmbeddings(
            api_key=self.api_key,
            base_url=self.base_url,
            model="text-embedding-3-large"
        )
    
    def generate(self, prompt: str, **kwargs) -> str:
        response = self.chat_model.invoke(prompt)
        return response.content
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        response = self.chat_model.invoke(messages)
        return response.content
    
    def get_embeddings(self, text: str) -> List[float]:
        return self.embeddings_model.embed_query(text) 