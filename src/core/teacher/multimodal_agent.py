from typing import Dict, List, Optional, Any
from src.core.teacher.base_agent import BaseAgent, AgentConfig
from src.llm.multimodal import MultimodalClient
from src.core.knowledge.knowledge_base import KnowledgeBase
from src.core.knowledge.enhanced_knowledge_base import EnhancedKnowledgeBase
from src.core.knowledge.multimodal_knowledge_processor import MultimodalKnowledgeProcessor
from src.core.knowledge.ocr_processor import OCRProcessor
from src.core.knowledge.pdf_processor import PDFProcessor
import logging

logger = logging.getLogger(__name__)

class MultimodalAgent(BaseAgent):
    """
    多模态代理，负责处理图片、PDF等多模态内容的教学功能。
    包括多模态内容处理、知识库集成、教学内容生成等。
    """

    def __init__(
        self,
        llm: MultimodalClient,
        config: AgentConfig,
        knowledge_base: Optional[KnowledgeBase] = None
    ):
        super().__init__(llm, config)
        if not isinstance(llm, MultimodalClient):
            raise ValueError("MultimodalAgent requires a MultimodalClient instance for its LLM.")
        
        self.multimodal_client: MultimodalClient = llm
        self.knowledge_base = knowledge_base
        self.multimodal_processor = None
        logger.info(f"MultimodalAgent initialized with model: {self.config.model}")

    def init_multimodal_processor(self, multimodal_config: Dict) -> None:
        """初始化多模态处理器"""
        try:
            # 获取处理模式配置
            processing_modes = multimodal_config.get("processing_modes", {})
            multimodal_mode = processing_modes.get("multimodal_mode", {})
            ocr_gpt_mode = processing_modes.get("ocr_gpt_mode", {})
            
            # 设置多模态客户端的备用LLM
            if ocr_gpt_mode.get("enabled", True) and ocr_gpt_mode.get("fallback_llm"):
                fallback_config = ocr_gpt_mode["fallback_llm"]
                from src.llm.openai import OpenAILLM
                fallback_llm = OpenAILLM(
                    api_key=fallback_config.get("api_key", "dummy-key"),
                    base_url=fallback_config.get("base_url", "http://localhost:8000/v1"),
                    model=fallback_config.get("model", "gpt-3.5-turbo")
                )
                self.multimodal_client.fallback_llm = fallback_llm
                logger.info("✅ 备用LLM已配置")
            
            # 创建OCR处理器
            ocr_processor = OCRProcessor(
                multimodal_client=self.multimodal_client,
                tesseract_path=multimodal_config.get("tesseract_path"),
                language=multimodal_config.get("language", "eng+chi_sim")
            )
            
            # 创建PDF处理器
            pdf_processor = PDFProcessor(
                multimodal_client=self.multimodal_client,
                extract_images=multimodal_config.get("extract_images", True),
                extract_tables=multimodal_config.get("extract_tables", True),
                image_output_dir=multimodal_config.get("image_output_dir", "./data/extracted_images")
            )
            
            # 创建多模态知识处理器
            self.multimodal_processor = MultimodalKnowledgeProcessor(
                multimodal_client=self.multimodal_client,
                knowledge_base=self.knowledge_base,
                ocr_processor=ocr_processor,
                pdf_processor=pdf_processor
            )
            
            # 保存处理模式配置
            self.processing_modes = {
                "multimodal_mode": multimodal_mode,
                "ocr_gpt_mode": ocr_gpt_mode
            }
            
            logger.info("✅ 多模态处理器初始化成功")
            logger.info(f"  • 多模态模式: {'启用' if multimodal_mode.get('enabled', True) else '禁用'}")
            logger.info(f"  • OCR+GPT模式: {'启用' if ocr_gpt_mode.get('enabled', True) else '禁用'}")
        except Exception as e:
            logger.error(f"❌ 多模态处理器初始化失败: {str(e)}")
            self.multimodal_processor = None

    def process_multimodal_knowledge(
        self, 
        file_path: str, 
        topic: str = "",
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict:
        """处理多模态知识文件"""
        if not self.multimodal_processor:
            logger.warning("⚠️ 多模态处理器未初始化")
            return {
                "success": False,
                "error": "多模态处理器未初始化",
                "file_path": file_path
            }
        
        logger.info(f"📚 开始处理多模态知识文件: {file_path}")
        
        try:
            result = self.multimodal_processor.process_file(
                file_path=file_path,
                topic=topic,
                generate_summary=generate_summary,
                add_to_knowledge_base=add_to_knowledge_base
            )
            
            if result["success"]:
                logger.info(f"✅ 多模态知识处理成功: {file_path}")
            else:
                logger.warning(f"⚠️ 多模态知识处理失败: {file_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ 多模态知识处理异常: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "file_path": file_path
            }

    def process_multimodal_directory(
        self, 
        directory_path: str,
        topic: str = "",
        recursive: bool = True,
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict:
        """批量处理多模态知识目录"""
        if not self.multimodal_processor:
            logger.warning("⚠️ 多模态处理器未初始化")
            return {
                "success": False,
                "error": "多模态处理器未初始化",
                "directory_path": directory_path
            }
        
        logger.info(f"📁 开始批量处理多模态知识目录: {directory_path}")
        
        try:
            result = self.multimodal_processor.process_directory(
                directory_path=directory_path,
                topic=topic,
                recursive=recursive,
                generate_summary=generate_summary,
                add_to_knowledge_base=add_to_knowledge_base
            )
            
            if result["success"]:
                logger.info(f"✅ 多模态目录处理成功: {result['successful_count']}/{result['total_files']} 文件")
            else:
                logger.warning(f"⚠️ 多模态目录处理失败: {directory_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ 多模态目录处理异常: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "directory_path": directory_path
            }

    def analyze_image_content(
        self, 
        image_path: str, 
        analysis_type: str = "general",
        topic: str = ""
    ) -> str:
        """分析图片内容"""
        if not self.multimodal_processor:
            logger.warning("⚠️ 多模态处理器未初始化")
            return "多模态处理器未初始化"
        
        try:
            if analysis_type == "ocr":
                # OCR文字提取
                result = self.multimodal_processor.ocr_processor.extract_text_from_image(image_path)
                return result["extracted_text"] if result["success"] else "OCR提取失败"
            
            elif analysis_type == "structure":
                # 文档结构分析
                return self.multimodal_processor.multimodal_client.analyze_document_structure(image_path)
            
            else:
                # 通用图片分析
                prompt = f"请详细分析这张图片的内容，主题是：{topic}。请提供全面的描述和分析。"
                return self.multimodal_processor.multimodal_client.analyze_image(image_path, prompt)
                
        except Exception as e:
            logger.error(f"❌ 图片内容分析失败: {str(e)}")
            return f"图片分析失败: {str(e)}"

    def generate_teaching_content_from_multimodal(
        self, 
        text_content: str,
        image_paths: List[str] = None,
        topic: str = ""
    ) -> str:
        """基于多模态内容生成教学内容"""
        if not self.multimodal_processor:
            logger.warning("⚠️ 多模态处理器未初始化")
            return "多模态处理器未初始化"
        
        try:
            return self.multimodal_processor.multimodal_client.generate_teaching_content(
                text_content=text_content,
                image_paths=image_paths or [],
                topic=topic
            )
        except Exception as e:
            logger.error(f"❌ 多模态教学内容生成失败: {str(e)}")
            return f"教学内容生成失败: {str(e)}"

    def get_multimodal_processing_statistics(self, results: List[Dict]) -> Dict:
        """获取多模态处理统计信息"""
        if not self.multimodal_processor:
            return {"error": "多模态处理器未初始化"}
        
        return self.multimodal_processor.get_processing_statistics(results)

    def generate_teaching_content_with_multimodal(
        self,
        question: str,
        level: str,
        score: float,
        sub_goals: Dict,
        answer: str,
        use_multimodal: bool = True
    ) -> Dict:
        """生成包含多模态内容的教案"""
        try:
            logger.info(f"📚 开始生成多模态教案: {question[:50]}...")
            
            # 1. 从知识库检索相关内容
            relevant_content = []
            if self.knowledge_base and hasattr(self.knowledge_base, 'similarity_search'):
                # 使用增强版知识库进行搜索
                if isinstance(self.knowledge_base, EnhancedKnowledgeBase):
                    # 搜索文本内容
                    text_docs = self.knowledge_base.similarity_search(question, k=3)
                    relevant_content.extend([doc.page_content for doc in text_docs])
                    
                    # 如果启用多模态，搜索多模态内容
                    if use_multimodal:
                        multimodal_docs = self.knowledge_base.search_multimodal_content(question, k=2)
                        relevant_content.extend([doc.page_content for doc in multimodal_docs])
                        logger.info(f"🔍 检索到 {len(multimodal_docs)} 条多模态内容")
                else:
                    # 使用传统知识库
                    docs = self.knowledge_base.similarity_search(question, k=3)
                    relevant_content.extend([doc.page_content for doc in docs])
            
            # 2. 构建增强的输入
            enhanced_inputs = {
                "question": question,
                "level": level,
                "level_score": score,
                "sub_goals": sub_goals,
                "answer": answer,
                "relevant_content": relevant_content,
                "use_multimodal": use_multimodal
            }
            
            # 3. 使用多模态客户端生成内容
            result = self.multimodal_client.generate(
                prompt=f"基于以下信息生成教学内容：\n问题：{question}\n相关内容：{relevant_content}\n请生成详细的教学内容。"
            )
            
            # 4. 添加多模态内容标识
            if use_multimodal and relevant_content:
                result_dict = {
                    "summary": result,
                    "urls": [],
                    "multimodal_content_used": True,
                    "multimodal_content_count": len([
                        content for content in relevant_content 
                        if "多模态" in content or "图片" in content or "PDF" in content
                    ])
                }
            else:
                result_dict = {
                    "summary": result,
                    "urls": [],
                    "multimodal_content_used": False,
                    "multimodal_content_count": 0
                }
            
            logger.info(f"✅ 多模态教案生成完成: 使用多模态={use_multimodal}, 相关内容={len(relevant_content)}条")
            return result_dict
            
        except Exception as e:
            logger.error(f"❌ 多模态教案生成失败: {str(e)}")
            return {
                "summary": f"教案生成失败: {str(e)}",
                "urls": [],
                "multimodal_content_used": False,
                "multimodal_content_count": 0
            }

    def integrate_multimodal_knowledge_to_teaching(
        self,
        teaching_content: str,
        question: str,
        use_multimodal: bool = True
    ) -> str:
        """将多模态知识集成到教学内容中"""
        if not self.knowledge_base or not use_multimodal:
            return teaching_content
        
        try:
            # 搜索相关的多模态内容
            if isinstance(self.knowledge_base, EnhancedKnowledgeBase):
                multimodal_docs = self.knowledge_base.search_multimodal_content(question, k=2)
                
                if multimodal_docs:
                    # 构建多模态内容补充
                    multimodal_supplement = "\n\n## 📚 相关多模态资源\n"
                    for i, doc in enumerate(multimodal_docs, 1):
                        source = doc.metadata.get("source", "未知来源")
                        topic = doc.metadata.get("topic", "")
                        multimodal_supplement += f"\n### 资源 {i}: {source}\n"
                        if topic:
                            multimodal_supplement += f"**主题**: {topic}\n"
                        multimodal_supplement += f"**内容**: {doc.page_content[:200]}...\n"
                    
                    # 将多模态内容添加到教学内容
                    enhanced_content = teaching_content + multimodal_supplement
                    logger.info(f"✅ 已集成 {len(multimodal_docs)} 条多模态内容到教案")
                    return enhanced_content
            
            return teaching_content
            
        except Exception as e:
            logger.error(f"❌ 多模态知识集成失败: {str(e)}")
            return teaching_content

    def analyze_image_with_modes(
        self,
        image_path: str,
        prompt: str = "请详细描述这张图片的内容",
        use_multimodal: bool = True
    ) -> str:
        """使用两种模式分析图片"""
        try:
            if use_multimodal:
                # 多模态模式
                return self.multimodal_client.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                    use_multimodal=True
                )
            else:
                # OCR+普通GPT模式
                return self.multimodal_client.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                    use_multimodal=False
                )
        except Exception as e:
            logger.error(f"❌ 图片分析失败: {str(e)}")
            return f"图片分析失败: {str(e)}"

    def extract_text_with_modes(
        self,
        image_path: str,
        use_multimodal: bool = True
    ) -> str:
        """使用两种模式提取文字"""
        try:
            return self.multimodal_client.extract_text_from_image(
                image_path=image_path,
                use_multimodal=use_multimodal
            )
        except Exception as e:
            logger.error(f"❌ 文字提取失败: {str(e)}")
            return f"文字提取失败: {str(e)}"

    def get_knowledge_base_statistics(self) -> Dict:
        """获取知识库统计信息"""
        if not self.knowledge_base:
            return {"error": "知识库未初始化"}
        
        if isinstance(self.knowledge_base, EnhancedKnowledgeBase):
            return self.knowledge_base.get_statistics()
        else:
            return {
                "total_documents": len(self.knowledge_base.get_documents()),
                "vectorstore_initialized": False
            }
    
    def analyze_with_configured_mode(
        self,
        image_path: str,
        prompt: str = "请详细描述这张图片的内容",
        preferred_mode: str = "auto"
    ) -> Dict:
        """根据配置选择处理模式分析图片"""
        try:
            def _is_failure(text: str) -> bool:
                if not isinstance(text, str):
                    return False
                lowered = text.lower()
                return (
                    text.startswith("图片分析失败") or
                    text.startswith("备用分析失败") or
                    text.startswith("多模态OCR提取失败") or
                    "failed" in lowered or
                    "error" in lowered or
                    "500" in lowered
                )

            if not hasattr(self, 'processing_modes'):
                # 如果没有配置，使用默认多模态模式
                result = self.multimodal_client.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                    use_multimodal=True
                )
                return {
                    "result": result,
                    "mode_used": "multimodal",
                    "success": not _is_failure(result)
                }
            
            multimodal_mode = self.processing_modes.get("multimodal_mode", {})
            ocr_gpt_mode = self.processing_modes.get("ocr_gpt_mode", {})
            
            # 根据偏好选择模式
            if preferred_mode == "multimodal" and multimodal_mode.get("enabled", True):
                result = self.multimodal_client.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                    use_multimodal=True
                )
                return {
                    "result": result,
                    "mode_used": "multimodal",
                    "success": not _is_failure(result)
                }
            elif preferred_mode == "ocr_gpt" and ocr_gpt_mode.get("enabled", True):
                # 使用OCRProcessor进行本地OCR，随后用fallback LLM进行分析
                extracted = ""
                try:
                    if self.multimodal_processor and self.multimodal_processor.ocr_processor:
                        ocr_res = self.multimodal_processor.ocr_processor.extract_text_from_image(image_path)
                        if isinstance(ocr_res, dict) and ocr_res.get("success"):
                            extracted = ocr_res.get("extracted_text", "")
                except Exception as _:
                    extracted = ""
                if not extracted:
                    # 兜底：尝试多模态OCR一次（若可用）
                    try:
                        extracted = self.multimodal_client.extract_text_from_image(image_path, use_multimodal=False)
                    except Exception as _:
                        extracted = ""
                if self.multimodal_client.fallback_llm and extracted:
                    analysis_prompt = f"基于以下OCR文字，请完成分析：\n\n{extracted}\n\n分析要求：{prompt}\n\n请给出清晰、结构化的结果。"
                    result = self.multimodal_client.fallback_llm.generate(analysis_prompt)
                else:
                    result = extracted or ""
                return {
                    "result": result,
                    "mode_used": "ocr_gpt",
                    "success": bool(result) and not _is_failure(result)
                }
            elif preferred_mode == "auto":
                # 自动选择：优先多模态，失败则使用OCR+GPT
                try:
                    result = self.multimodal_client.analyze_image(
                        image_path=image_path,
                        prompt=prompt,
                        use_multimodal=True
                    )
                    if not _is_failure(result):
                        return {
                            "result": result,
                            "mode_used": "multimodal",
                            "success": True
                        }
                    # 若判定失败，继续尝试OCR+GPT
                    logger.warning("多模态模式返回失败内容，尝试OCR+GPT模式…")
                except Exception as e:
                    logger.warning(f"多模态模式失败，尝试OCR+GPT模式: {str(e)}")
                # 无论是失败内容还是异常，均尝试 OCR+GPT 回退
                if ocr_gpt_mode.get("enabled", True):
                    # 与显式 ocr_gpt 分支相同：本地OCR -> fallback LLM
                    extracted = ""
                    try:
                        if self.multimodal_processor and self.multimodal_processor.ocr_processor:
                            ocr_res = self.multimodal_processor.ocr_processor.extract_text_from_image(image_path)
                            if isinstance(ocr_res, dict) and ocr_res.get("success"):
                                extracted = ocr_res.get("extracted_text", "")
                    except Exception:
                        extracted = ""
                    if not extracted:
                        try:
                            extracted = self.multimodal_client.extract_text_from_image(image_path, use_multimodal=False)
                        except Exception:
                            extracted = ""
                    if self.multimodal_client.fallback_llm and extracted:
                        analysis_prompt = f"基于以下OCR文字，请完成分析：\n\n{extracted}\n\n分析要求：{prompt}\n\n请给出清晰、结构化的结果。"
                        result = self.multimodal_client.fallback_llm.generate(analysis_prompt)
                    else:
                        result = extracted or ""
                    return {
                        "result": result,
                        "mode_used": "ocr_gpt",
                        "success": bool(result) and not _is_failure(result)
                    }
                else:
                    return {
                        "result": "多模态失败且OCR+GPT回退未启用",
                        "mode_used": "multimodal",
                        "success": False
                    }
            else:
                raise ValueError(f"不支持的处理模式: {preferred_mode}")
                
        except Exception as e:
            logger.error(f"❌ 图片分析失败: {str(e)}")
            return {
                "result": f"分析失败: {str(e)}",
                "mode_used": "none",
                "success": False,
                "error": str(e)
            }
    
    def extract_text_with_configured_mode(
        self,
        image_path: str,
        preferred_mode: str = "auto"
    ) -> Dict:
        """根据配置选择处理模式提取文字"""
        try:
            def _is_failure(text: str) -> bool:
                if not isinstance(text, str):
                    return False
                lowered = text.lower()
                return (
                    text.startswith("图片分析失败") or
                    text.startswith("备用分析失败") or
                    text.startswith("多模态OCR提取失败") or
                    "failed" in lowered or
                    "error" in lowered or
                    "500" in lowered
                )
            if not hasattr(self, 'processing_modes'):
                # 如果没有配置，使用默认多模态模式
                result = self.multimodal_client.extract_text_from_image(
                    image_path=image_path,
                    use_multimodal=True
                )
                return {
                    "result": result,
                    "mode_used": "multimodal",
                    "success": not _is_failure(result)
                }
            
            multimodal_mode = self.processing_modes.get("multimodal_mode", {})
            ocr_gpt_mode = self.processing_modes.get("ocr_gpt_mode", {})
            
            # 根据偏好选择模式
            if preferred_mode == "multimodal" and multimodal_mode.get("enabled", True):
                result = self.multimodal_client.extract_text_from_image(
                    image_path=image_path,
                    use_multimodal=True
                )
                return {
                    "result": result,
                    "mode_used": "multimodal",
                    "success": not _is_failure(result)
                }
            elif preferred_mode == "ocr_gpt" and ocr_gpt_mode.get("enabled", True):
                result = self.multimodal_client.extract_text_from_image(
                    image_path=image_path,
                    use_multimodal=False
                )
                return {
                    "result": result,
                    "mode_used": "ocr_gpt",
                    "success": not _is_failure(result)
                }
            elif preferred_mode == "auto":
                # 自动选择：优先多模态，失败则使用OCR+GPT
                try:
                    result = self.multimodal_client.extract_text_from_image(
                        image_path=image_path,
                        use_multimodal=True
                    )
                    if not _is_failure(result):
                        return {
                            "result": result,
                            "mode_used": "multimodal",
                            "success": True
                        }
                    logger.warning("多模态OCR返回失败内容，尝试OCR+GPT模式…")
                except Exception as e:
                    logger.warning(f"多模态OCR失败，尝试OCR+GPT模式: {str(e)}")
                    if ocr_gpt_mode.get("enabled", True):
                        result = self.multimodal_client.extract_text_from_image(
                            image_path=image_path,
                            use_multimodal=False
                        )
                        return {
                            "result": result,
                            "mode_used": "ocr_gpt",
                        "success": not _is_failure(result)
                        }
                    else:
                        raise e
            else:
                raise ValueError(f"不支持的处理模式: {preferred_mode}")
                
        except Exception as e:
            logger.error(f"❌ 文字提取失败: {str(e)}")
            return {
                "result": f"提取失败: {str(e)}",
                "mode_used": "none",
                "success": False,
                "error": str(e)
            }
