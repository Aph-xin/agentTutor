import os
import yaml
from typing import Dict
from pathlib import Path
from dotenv import load_dotenv

def load_agent_config() -> Dict:
    """
    Load agent configuration from YAML file
    
    Returns:
        Dictionary containing agent configurations
    """
    # Load environment variables from .env file
    load_dotenv()
    
    config_path = Path(__file__).parent / "agent_config.yaml"
    
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            
        # Replace environment variables
        def replace_env_vars(obj):
            """Recursively replace environment variables"""
            if isinstance(obj, dict):
                for key, value in obj.items():
                    obj[key] = replace_env_vars(value)
            elif isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
                env_var = obj[2:-1]
                env_value = os.getenv(env_var)
                if env_value is None:
                    print(f"Warning: Environment variable {env_var} not found, keeping original value")
                    return obj
                return env_value
            return obj
        
        # Process all configuration sections
        config = replace_env_vars(config)
        
        return config
    except Exception as e:
        raise Exception(f"Failed to load agent configuration: {str(e)}") 