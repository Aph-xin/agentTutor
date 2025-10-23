from typing import Dict, List, Optional, Any, Union
import requests
import json
import base64
import logging
from pathlib import Path
from .base import BaseLLM

logger = logging.getLogger(__name__)

class MultimodalClient(BaseLLM):
    """Multimodal client supporting Qwen2.5-VL-7B-Instruct model"""
    
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "Pro/Qwen/Qwen2.5-VL-7B-Instruct",
        temperature: float = 0.7,
        max_tokens: int = 2048,
        fallback_llm=None,  # Fallback LLM client
        **kwargs
    ):
        super().__init__(api_key, base_url, model, temperature, **kwargs)
        self.max_tokens = max_tokens
        self.fallback_llm = fallback_llm  # Fallback LLM client
        self.session = requests.Session()
        self.session.headers.update({
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        })
    
    def _make_request(self, endpoint: str, data: Dict[str, Any]) -> Dict[str, Any]:
        """Send request to multimodal API"""
        try:
            url = f"{self.base_url.rstrip('/')}/{endpoint.lstrip('/')}"
            response = self.session.post(url, json=data, timeout=60)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            logger.error(f"Multimodal API request failed: {str(e)}")
            raise Exception(f"Failed to communicate with multimodal API: {str(e)}")
    
    def _encode_image(self, image_path: str) -> str:
        """Encode image to base64"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Failed to encode image {image_path}: {str(e)}")
            raise
    
    def analyze_image(
        self, 
        image_path: str, 
        prompt: str = "Please describe the content of this image in detail, including text, charts, structure and all visible information.",
        use_multimodal: bool = True,
        **kwargs
    ) -> str:
        """Analyze image content - supports two modes"""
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
        """Use multimodal model to directly analyze image"""
        try:
            # Encode image
            image_data = self._encode_image(image_path)
            
            # Build messages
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
            
            # Send request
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
            # If multimodal fails, try fallback
            if self.fallback_llm:
                logger.info("🔄 Multimodal analysis failed, trying fallback LLM...")
                return self._analyze_image_with_fallback(image_path, prompt, **kwargs)
            else:
                return f"Image analysis failed: {str(e)}"
    
    def _analyze_image_with_fallback(
        self, 
        image_path: str, 
        prompt: str,
        **kwargs
    ) -> str:
        """Use fallback LLM to analyze image (requires OCR text extraction first)"""
        if not self.fallback_llm:
            return "Fallback LLM not configured, cannot analyze image"
        
        try:
            logger.info("📝 Using fallback LLM mode: OCR text extraction required")
            
            # Use multimodal model for OCR extraction
            ocr_prompt = """Please extract all text content from this image, including:
1. Titles and subtitles
2. Main text content
3. Text in charts
4. Labels and annotations
5. Any other visible text

Please maintain the original format and structure, and mark unclear text."""
            
            # Use multimodal model to extract text
            ocr_text = self._analyze_image_with_multimodal(image_path, ocr_prompt, **kwargs)
            
            # If OCR extraction successful, use fallback LLM for analysis
            if ocr_text and not ocr_text.startswith("Image analysis failed"):
                analysis_prompt = f"""
Based on the following text content extracted from the image, please analyze:

Extracted text:
{ocr_text}

Analysis requirements:
{prompt}

Please provide detailed analysis results.
"""
                
                # Use fallback LLM for analysis
                return self.fallback_llm.generate(analysis_prompt, **kwargs)
            else:
                # OCR failed, return error message
                return f"OCR extraction failed, cannot perform text analysis. Original error: {ocr_text}"
            
        except Exception as e:
            logger.error(f"Fallback image analysis failed: {str(e)}")
            return f"Fallback analysis failed: {str(e)}"
    
    def extract_text_from_image(
        self, 
        image_path: str,
        use_multimodal: bool = True,
        **kwargs
    ) -> str:
        """Extract text from image (OCR functionality)"""
        if use_multimodal:
            prompt = """Please extract all text content from this image, including:
1. Titles and subtitles
2. Main text content
3. Text in charts
4. Labels and annotations
5. Any other visible text

Please maintain the original format and structure, and mark unclear text."""
            return self.analyze_image(image_path, prompt, use_multimodal=True, **kwargs)
        else:
            # Use fallback LLM mode: first use multimodal model for OCR, then use regular LLM for processing
            if not self.fallback_llm:
                return "Fallback LLM not configured, cannot extract text"
            
            logger.info("📝 Using fallback LLM mode: first use multimodal model for OCR, then use regular LLM for processing")
            
            try:
                # First use multimodal model to extract text
                ocr_prompt = """Please extract all text content from this image, including:
1. Titles and subtitles
2. Main text content
3. Text in charts
4. Labels and annotations
5. Any other visible text

Please maintain the original format and structure, and mark unclear text."""
                
                # Use multimodal model for OCR
                ocr_result = self._analyze_image_with_multimodal(image_path, ocr_prompt, **kwargs)
                
                if ocr_result and not ocr_result.startswith("Image analysis failed"):
                    # OCR successful, use fallback LLM for further processing
                    processing_prompt = f"""
Please organize and optimize the following text extracted from the image:

Original extracted text:
{ocr_result}

Please:
1. Organize text format to make it more readable
2. Identify and mark important information
3. Maintain the integrity and accuracy of the original text
4. Mark unclear text if any

Organized text:
"""
                    
                    # Use fallback LLM to process OCR results
                    processed_text = self.fallback_llm.generate(processing_prompt, **kwargs)
                    return processed_text
                else:
                    return f"Multimodal OCR extraction failed: {ocr_result}"
                    
            except Exception as e:
                logger.error(f"Fallback OCR processing failed: {str(e)}")
                return f"Fallback OCR processing failed: {str(e)}"
    
    def analyze_document_structure(
        self, 
        image_path: str,
        **kwargs
    ) -> str:
        """Analyze document structure"""
        prompt = """Please analyze the structure of this document, including:
1. Document type (report, paper, manual, etc.)
2. Main sections and headings
3. Location of charts and tables
4. Key information points
5. Overall organization of the document

Please provide a structured analysis result."""
        
        return self.analyze_image(image_path, prompt, **kwargs)
    
    def summarize_multimodal_content(
        self,
        text_content: str,
        image_paths: List[str] = None,
        prompt: str = None,
        **kwargs
    ) -> str:
        """Summarize multimodal content"""
        if not prompt:
            prompt = """Based on the provided text and image content, generate a comprehensive knowledge summary, including:
1. Main concepts and key points
2. Key information extraction
3. Relationships between knowledge points
4. Learning suggestions and focus areas
5. Practical application examples

Please ensure the summary is accurate, comprehensive and easy to understand."""
        
        # Build message content
        content = [{"type": "text", "text": f"Text content:\n{text_content}\n\n{prompt}"}]
        
        # Add images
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
        
        # Send request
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
            return f"Multimodal summarization failed: {str(e)}"
    
    def generate_teaching_content(
        self,
        text_content: str,
        image_paths: List[str] = None,
        topic: str = "",
        **kwargs
    ) -> str:
        """Generate teaching content based on multimodal content"""
        prompt = f"""Based on the following content, generate a knowledge summary suitable for teaching, with the theme: {topic}

Please generate teaching content that includes the following sections:
1. Core concept explanations
2. Key knowledge points
3. Practical application examples
4. Learning point summaries
5. Related exercise suggestions

Please ensure the content is accurate, easy to understand and suitable for teaching use."""
        
        return self.summarize_multimodal_content(
            text_content, image_paths, prompt, **kwargs
        )
    
    def health_check(self) -> bool:
        """Check multimodal API health status"""
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=5)
            return response.status_code == 200
        except:
            return False
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate text response"""
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, **kwargs)
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate chat response"""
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
        """Get text embeddings (multimodal model may not support, returns placeholder)"""
        logger.warning("Multimodal model may not support embeddings directly. Using placeholder.")
        return [0.0] * 1536  # Return fixed length vector as placeholder
