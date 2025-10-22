#!/usr/bin/env python3
"""
合并LoRA适配器到基础模型
创建完整的DPO模型
"""

import os
import sys
import torch
import logging
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def merge_lora_model():
    """合并LoRA模型"""
    # 路径配置
    base_model_name = "/home/lyx/model/Llama-3.1-8B-Instruct"
    lora_path = "/home/lyx/project/saved_models/dpo-8b"
    output_path = "/home/lyx/model/dpo-8b-merged"
    
    logger.info("开始合并LoRA模型...")
    logger.info(f"基础模型: {base_model_name}")
    logger.info(f"LoRA路径: {lora_path}")
    logger.info(f"输出路径: {output_path}")
    
    try:
        # 创建输出目录
        Path(output_path).mkdir(parents=True, exist_ok=True)
        
        # 加载基础模型
        logger.info("加载基础模型...")
        model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # 加载LoRA适配器
        logger.info("加载LoRA适配器...")
        model = PeftModel.from_pretrained(model, lora_path)
        
        # 合并模型
        logger.info("合并模型...")
        merged_model = model.merge_and_unload()
        
        # 保存合并后的模型
        logger.info("保存合并后的模型...")
        merged_model.save_pretrained(
            output_path,
            safe_serialization=True,
            max_shard_size="5GB"
        )
        
        # 复制tokenizer文件
        logger.info("复制tokenizer文件...")
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        tokenizer.save_pretrained(output_path)
        
        # 复制其他必要文件
        import shutil
        for file in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
            src = Path(lora_path) / file
            dst = Path(output_path) / file
            if src.exists():
                shutil.copy2(src, dst)
                logger.info(f"复制文件: {file}")
        
        logger.info("✅ 模型合并完成!")
        logger.info(f"合并后的模型路径: {output_path}")
        return output_path
        
    except Exception as e:
        logger.error(f"❌ 模型合并失败: {str(e)}")
        return None

def verify_merged_model(model_path):
    """验证合并后的模型"""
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
        logger.error(f"❌ 缺少文件: {missing_files}")
        return False
    
    # 检查模型权重文件
    model_files = list(model_path.glob("*.safetensors"))
    if not model_files:
        logger.error("❌ 未找到模型权重文件")
        return False
    
    logger.info(f"✅ 找到 {len(model_files)} 个模型权重文件")
    logger.info("✅ 合并后的模型验证通过")
    return True

def main():
    """主函数"""
    print("🚀 合并LoRA模型")
    print("=" * 50)
    
    # 检查LoRA模型是否存在
    lora_path = Path("/home/lyx/project/saved_models/dpo-8b")
    if not lora_path.exists():
        logger.error(f"❌ LoRA模型路径不存在: {lora_path}")
        return None
    
    # 检查是否已存在合并后的模型
    output_path = "/home/lyx/project/saved_models/dpo-8b-merged"
    if Path(output_path).exists() and verify_merged_model(output_path):
        logger.info("✅ 合并后的模型已存在，跳过合并")
        return output_path
    
    # 合并模型
    merged_path = merge_lora_model()
    
    if merged_path and verify_merged_model(merged_path):
        logger.info("🎉 模型合并成功!")
        logger.info(f"合并后的模型路径: {merged_path}")
        logger.info("现在可以使用合并后的模型进行部署了")
        return merged_path
    else:
        logger.error("❌ 模型合并失败")
        return None

if __name__ == "__main__":
    main()
