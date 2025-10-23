#!/usr/bin/env python3
"""
Merge LoRA adapter to base model
Create complete DPO model
"""

import os
import sys
import torch
import logging
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def merge_lora_model():
    """Merge LoRA model"""
    # Path configuration
    base_model_name = "/path/to/model/Llama-3.1-8B-Instruct"
    lora_path = "/path/to/project/saved_models/dpo-8b"
    output_path = "/path/to/model/dpo-8b-merged"
    
    logger.info("Starting LoRA model merge...")
    logger.info(f"Base model: {base_model_name}")
    logger.info(f"LoRA path: {lora_path}")
    logger.info(f"Output path: {output_path}")
    
    try:
        # Create output directory
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        # Load base model
        logger.info("Loading base model...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Load LoRA adapter
        logger.info("Loading LoRA adapter...")
        model = PeftModel.from_pretrained(model, lora_path)
        
        # Merge model
        logger.info("Merging model...")
        merged_model = model.merge_and_unload()
        
        # Save merged model
        logger.info("Saving merged model...")
        merged_model.save_pretrained(
            output_path,
            safe_serialization=True,
            max_shard_size="5GB"
        )
        
        # Copy tokenizer files
        logger.info("Copying tokenizer files...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        tokenizer.save_pretrained(output_path)
        
        # Copy other necessary files
        import shutil
        for file in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
            src = Path(lora_path) / file
            dst = Path(output_path) / file
            if src.exists():
                shutil.copy2(src, dst)
                logger.info(f"Copied file: {file}")
        
        logger.info("✅ Model merge completed!")
        logger.info(f"Merged model path: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"❌ Model merge failed: {str(e)}")
        return None

def verify_merged_model(model_path):
    """Verify merged model"""
    model_path = Path(model_path)
    required_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json"
    ]
    
    missing_files = []
    for file in required_files:
        if not (model_path / file).exists():
            missing_files.append(file)
    
    if missing_files:
        logger.error(f"❌ Missing files: {missing_files}")
        return False
    
    # Check model weight files
    model_files = list(model_path.glob("*.safetensors"))
    if not model_files:
        logger.error("❌ No model weight files found")
        return False
    return True

def main():
    """Main function"""
    print("🚀 Merging LoRA model")
    print("=" * 50)
    
    # Check if LoRA model exists
    lora_path = Path("/path/to/project/saved_models/dpo-8b")
    if not lora_path.exists():
        logger.error(f"❌ LoRA model path does not exist: {lora_path}")
        return None
    
    # Check if merged model already exists
    output_path = "/path/to/project/saved_models/dpo-8b-merged"
    if Path(output_path).exists() and verify_merged_model(output_path):
        logger.info("✅ Merged model already exists, skipping merge")
        return output_path
    
    # Merge model
    merged_path = merge_lora_model()
    
    if merged_path and verify_merged_model(merged_path):
        logger.info(f"Merged model path: {merged_path}")
        return merged_path
    else:
        logger.error("❌ Model merge failed")
        return None

if __name__ == "__main__":
    main()
