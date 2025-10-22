from dataclasses import dataclass
from typing import Optional

@dataclass
class LLMConfig:
    """Configuration for LLM services."""
    api_key: str
    base_url: Optional[str] = None
    model: str = "gpt-3.5-turbo"
    temperature: float = 0.7
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> 'LLMConfig':
        return cls(**config_dict)

@dataclass
class VectorStoreConfig:
    """Configuration for vector store."""
    persist_directory: str = "./data/chroma_db"
    collection_name: str = "rag-chroma"
    chunk_size: int = 500
    chunk_overlap: int = 200

@dataclass
class TeachingConfig:
    """Configuration for teaching parameters."""
    level: str = "memory"
    score: float = 0.2
    question_type: str = "normal" 