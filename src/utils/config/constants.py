"""Constants used throughout the application."""

# Learning levels
LEARNING_LEVELS = [
    "memory",
    "comprehension",
    "application",
    "analysis",
    "evaluation",
    "creation"
]

# Default configurations
DEFAULT_LLM_CONFIG = {
    "api_key": "your-api-key",
    "base_url": "your-base-url",
    "model": "gpt-3.5-turbo",
    "temperature": 0.7
}

# Vector store settings
DEFAULT_VECTOR_STORE_CONFIG = {
    "persist_directory": "./data/chroma_db",
    "collection_name": "rag-chroma",
    "chunk_size": 500,
    "chunk_overlap": 200
}

# Teaching settings
DEFAULT_TEACHING_CONFIG = {
    "level": "memory",
    "score": 0.2,
    "question_type": "normal"
} 