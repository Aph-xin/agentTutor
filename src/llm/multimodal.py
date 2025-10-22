from typing import Dict, List, Optional, Any, Union
import requests
import json
import base64
import logging
from pathlib import Path
from .base import BaseLLM

logger = logging.getLogger(__name__)

class MultimodalClient(BaseLLM):
    """多模态客户端，支持Qwen2.5-VL-7B-Instruct模型"""
    
    def __init__(
        self,
        api_key: str,
        base_url: str = "http://35.220.164.252:3888/v1",
        model: str = "Pro/Qwen/Qwen2.5-VL-7B-Instruct",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        fallback_llm=None,  # 备用LLM客户端
        **kwargs
    ):
        super().__init__(api_key, base_url, model, temperature, **kwargs)
        self.max_tokens = max_tokens
        self.fallback_llm = fallback_llm  # 备用LLM客户端
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })
    
    def _make_request(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """向多模态API发送请求"""
        try:
            url = f"{self.base_url.rstrip('/')}/{endpoint.lstrip('/')}"
            response = self.session.post(url, json=data, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Multimodal API request failed: {str(e)}")
            raise Exception(f"Failed to communicate with multimodal API: {str(e)}")
    
    def _encode_image(self, image_path: str) -> str:
        """将图片编码为base64"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Failed to encode image {image_path}: {str(e)}")
            raise
    
    def analyze_image(
        self, 
        image_path: str, 
        prompt: str = "请详细描述这张图片的内容，包括文字、图表、结构等所有可见信息。",
        use_multimodal: bool = True,
        **kwargs
    ) -> str:
        """分析图片内容 - 支持两种模式"""
        if use_multimodal:
            return self._analyze_image_with_multimodal(image_path, prompt, **kwargs)
        else:
            return self._analyze_image_with_fallback(image_path, prompt, **kwargs)
    
    def _analyze_image_with_multimodal(
        self, 
        image_path: str, 
        prompt: str,
        **kwargs
    ) -> str:
        """使用多模态模型直接分析图片"""
        try:
            # 编码图片
            image_data = self._encode_image(image_path)
            
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_data}"
                            }
                        }
                    ]
                }
            ]
            
            # 发送请求
            data = {
                "model": self.model,
                "messages": messages,
                "temperature": kwargs.get('temperature', self.temperature),
                "max_tokens": kwargs.get('max_tokens', self.max_tokens)
            }
            
            response = self._make_request("/chat/completions", data)
            return response["choices"][0]["message"]["content"]
            
        except Exception as e:
            logger.error(f"Multimodal image analysis failed: {str(e)}")
            # 如果多模态失败，尝试备用方案
            if self.fallback_llm:
                logger.info("🔄 多模态分析失败，尝试使用备用LLM...")
                return self._analyze_image_with_fallback(image_path, prompt, **kwargs)
            else:
                return f"图片分析失败: {str(e)}"
    
    def _analyze_image_with_fallback(
        self, 
        image_path: str, 
        prompt: str,
        **kwargs
    ) -> str:
        """使用备用LLM分析图片（需要先OCR提取文字）"""
        if not self.fallback_llm:
            return "备用LLM未配置，无法分析图片"
        
        try:
            logger.info("📝 使用备用LLM模式：需要OCR提取文字")
            
            # 使用多模态模型进行OCR提取
            ocr_prompt = """请提取这张图片中的所有文字内容，包括：
1. 标题和副标题
2. 正文内容
3. 图表中的文字
4. 标签和注释
5. 任何其他可见的文字

请保持原文的格式和结构，如果文字不清晰请标注。"""
            
            # 使用多模态模型提取文字
            ocr_text = self._analyze_image_with_multimodal(image_path, ocr_prompt, **kwargs)
            
            # 如果OCR提取成功，使用备用LLM分析
            if ocr_text and not ocr_text.startswith("图片分析失败"):
                analysis_prompt = f"""
基于以下从图片中提取的文字内容，请进行分析：

提取的文字：
{ocr_text}

分析要求：
{prompt}

请提供详细的分析结果。
"""
                
                # 使用备用LLM分析
                return self.fallback_llm.generate(analysis_prompt, **kwargs)
            else:
                # OCR失败，返回错误信息
                return f"OCR提取失败，无法进行文字分析。原始错误: {ocr_text}"
            
        except Exception as e:
            logger.error(f"Fallback image analysis failed: {str(e)}")
            return f"备用分析失败: {str(e)}"
    
    def extract_text_from_image(
        self, 
        image_path: str,
        use_multimodal: bool = True,
        **kwargs
    ) -> str:
        """从图片中提取文字（OCR功能）"""
        if use_multimodal:
            prompt = """请提取这张图片中的所有文字内容，包括：
1. 标题和副标题
2. 正文内容
3. 图表中的文字
4. 标签和注释
5. 任何其他可见的文字

请保持原文的格式和结构，如果文字不清晰请标注。"""
            return self.analyze_image(image_path, prompt, use_multimodal=True, **kwargs)
        else:
            # 使用备用LLM模式，先用多模态模型OCR，再用普通LLM处理
            if not self.fallback_llm:
                return "备用LLM未配置，无法提取文字"
            
            logger.info("📝 使用备用LLM模式：先用多模态模型OCR，再用普通LLM处理")
            
            try:
                # 先用多模态模型提取文字
                ocr_prompt = """请提取这张图片中的所有文字内容，包括：
1. 标题和副标题
2. 正文内容
3. 图表中的文字
4. 标签和注释
5. 任何其他可见的文字

请保持原文的格式和结构，如果文字不清晰请标注。"""
                
                # 使用多模态模型进行OCR
                ocr_result = self._analyze_image_with_multimodal(image_path, ocr_prompt, **kwargs)
                
                if ocr_result and not ocr_result.startswith("图片分析失败"):
                    # OCR成功，使用备用LLM进一步处理
                    processing_prompt = f"""
请对以下从图片中提取的文字进行整理和优化：

原始提取文字：
{ocr_result}

请：
1. 整理文字格式，使其更易读
2. 识别和标注重要信息
3. 保持原文的完整性和准确性
4. 如果有不清晰的文字，请标注

整理后的文字：
"""
                    
                    # 使用备用LLM处理OCR结果
                    processed_text = self.fallback_llm.generate(processing_prompt, **kwargs)
                    return processed_text
                else:
                    return f"多模态OCR提取失败: {ocr_result}"
                    
            except Exception as e:
                logger.error(f"备用OCR处理失败: {str(e)}")
                return f"备用OCR处理失败: {str(e)}"
    
    def analyze_document_structure(
        self, 
        image_path: str,
        **kwargs
    ) -> str:
        """分析文档结构"""
        prompt = """请分析这个文档的结构，包括：
1. 文档类型（报告、论文、手册等）
2. 主要章节和标题
3. 图表和表格的位置
4. 关键信息点
5. 文档的整体组织方式

请提供结构化的分析结果。"""
        
        return self.analyze_image(image_path, prompt, **kwargs)
    
    def summarize_multimodal_content(
        self,
        text_content: str,
        image_paths: List[str] = None,
        prompt: str = None,
        **kwargs
    ) -> str:
        """总结多模态内容"""
        if not prompt:
            prompt = """请基于提供的文本和图片内容，生成一个综合性的知识总结，包括：
1. 主要概念和要点
2. 关键信息提取
3. 知识点之间的关联
4. 学习建议和重点
5. 实际应用示例

请确保总结准确、全面且易于理解。"""
        
        # 构建消息内容
        content = [{"type": "text", "text": f"文本内容：\n{text_content}\n\n{prompt}"}]
        
        # 添加图片
        if image_paths:
            for image_path in image_paths:
                try:
                    image_data = self._encode_image(image_path)
                    content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_data}"
                        }
                    })
                except Exception as e:
                    logger.warning(f"Failed to process image {image_path}: {str(e)}")
        
        messages = [{"role": "user", "content": content}]
        
        # 发送请求
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get('temperature', self.temperature),
            "max_tokens": kwargs.get('max_tokens', self.max_tokens)
        }
        
        try:
            response = self._make_request("/chat/completions", data)
            return response["choices"][0]["message"]["content"]
        except Exception as e:
            logger.error(f"Multimodal summarization failed: {str(e)}")
            return f"多模态总结失败: {str(e)}"
    
    def generate_teaching_content(
        self,
        text_content: str,
        image_paths: List[str] = None,
        topic: str = "",
        **kwargs
    ) -> str:
        """基于多模态内容生成教学内容"""
        prompt = f"""基于以下内容生成适合教学的知识总结，主题是：{topic}

请生成包含以下部分的教学内容：
1. 核心概念解释
2. 关键知识点
3. 实际应用示例
4. 学习要点总结
5. 相关练习建议

请确保内容准确、易懂且适合教学使用。"""
        
        return self.summarize_multimodal_content(
            text_content, image_paths, prompt, **kwargs
        )
    
    def health_check(self) -> bool:
        """检查多模态API健康状态"""
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def generate(self, prompt: str, **kwargs) -> str:
        """生成文本响应"""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, **kwargs)
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """生成聊天响应"""
        temperature = kwargs.get('temperature', self.temperature)
        max_tokens = kwargs.get('max_tokens', self.max_tokens)
        
        data = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False
        }
        
        try:
            response = self._make_request("/chat/completions", data)
            return response["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            logger.error(f"Failed to parse multimodal response: {str(e)}")
            return "Sorry, I couldn't generate a response."
    
    def get_embeddings(self, text: str) -> List[float]:
        """获取文本嵌入（多模态模型可能不支持，返回占位符）"""
        logger.warning("Multimodal model may not support embeddings directly. Using placeholder.")
        return [0.0] * 1536  # 返回固定长度向量作为占位符
