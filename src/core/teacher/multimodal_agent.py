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
    Multimodal agent responsible for handling multimodal content teaching functions including images, PDFs, etc.
    Includes multimodal content processing, knowledge base integration, and teaching content generation.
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
        """Initialize multimodal processor"""
        try:
            # Get processing mode configuration
            processing_modes = multimodal_config.get("processing_modes", {})
            multimodal_mode = processing_modes.get("multimodal_mode", {})
            ocr_gpt_mode = processing_modes.get("ocr_gpt_mode", {})
            
            # Set fallback LLM for multimodal client
            if ocr_gpt_mode.get("enabled", True) and ocr_gpt_mode.get("fallback_llm"):
                fallback_config = ocr_gpt_mode["fallback_llm"]
                from src.llm.openai import OpenAILLM
                fallback_llm = OpenAILLM(
                    api_key=fallback_config.get("api_key", "dummy-key"),
                    base_url=fallback_config.get("base_url", "http://your-server:8000/v1"),
                    model=fallback_config.get("model", "gpt-3.5-turbo")
                )
                self.multimodal_client.fallback_llm = fallback_llm
                logger.info("✅ Fallback LLM configured")
            
            # Create OCR processor
            ocr_processor = OCRProcessor(
                multimodal_client=self.multimodal_client,
                tesseract_path=multimodal_config.get("tesseract_path"),
                language=multimodal_config.get("language", "eng+chi_sim")
            )
            
            # Create PDF processor
            pdf_processor = PDFProcessor(
                multimodal_client=self.multimodal_client,
                extract_images=multimodal_config.get("extract_images", True),
                extract_tables=multimodal_config.get("extract_tables", True),
                image_output_dir=multimodal_config.get("image_output_dir", "./data/extracted_images")
            )
            
            # Create multimodal knowledge processor
            self.multimodal_processor = MultimodalKnowledgeProcessor(
                multimodal_client=self.multimodal_client,
                knowledge_base=self.knowledge_base,
                ocr_processor=ocr_processor,
                pdf_processor=pdf_processor
            )
            
            # Save processing mode configuration
            self.processing_modes = {
                "multimodal_mode": multimodal_mode,
                "ocr_gpt_mode": ocr_gpt_mode
            }
            
            logger.info("✅ Multimodal processor initialized successfully")
            logger.info(f"  • Multimodal mode: {'Enabled' if multimodal_mode.get('enabled', True) else 'Disabled'}")
            logger.info(f"  • OCR+GPT mode: {'Enabled' if ocr_gpt_mode.get('enabled', True) else 'Disabled'}")
        except Exception as e:
            logger.error(f"❌ Multimodal processor initialization failed: {str(e)}")
            self.multimodal_processor = None

    def process_multimodal_knowledge(
        self, 
        file_path: str, 
        topic: str = "",
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict:
        """Process multimodal knowledge file"""
        if not self.multimodal_processor:
            logger.warning("⚠️ Multimodal processor not initialized")
            return {
                "success": False,
                "error": "Multimodal processor not initialized",
                "file_path": file_path
            }
        
        logger.info(f"📚 Starting multimodal knowledge file processing: {file_path}")
        
        try:
            result = self.multimodal_processor.process_file(
                file_path=file_path,
                topic=topic,
                generate_summary=generate_summary,
                add_to_knowledge_base=add_to_knowledge_base
            )
            
            if result["success"]:
                logger.info(f"✅ Multimodal knowledge processing successful: {file_path}")
            else:
                logger.warning(f"⚠️ Multimodal knowledge processing failed: {file_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Multimodal knowledge processing exception: {str(e)}")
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
        """Batch process multimodal knowledge directory"""
        if not self.multimodal_processor:
            logger.warning("⚠️ Multimodal processor not initialized")
            return {
                "success": False,
                "error": "Multimodal processor not initialized",
                "directory_path": directory_path
            }
        
        logger.info(f"📁 Starting batch processing multimodal knowledge directory: {directory_path}")
        
        try:
            result = self.multimodal_processor.process_directory(
                directory_path=directory_path,
                topic=topic,
                recursive=recursive,
                generate_summary=generate_summary,
                add_to_knowledge_base=add_to_knowledge_base
            )
            
            if result["success"]:
                logger.info(f"✅ Multimodal directory processing successful: {result['successful_count']}/{result['total_files']} files")
            else:
                logger.warning(f"⚠️ Multimodal directory processing failed: {directory_path}")
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Multimodal directory processing exception: {str(e)}")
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
        """Analyze image content"""
        if not self.multimodal_processor:
            logger.warning("⚠️ Multimodal processor not initialized")
            return "Multimodal processor not initialized"
        
        try:
            if analysis_type == "ocr":
                # OCR text extraction
                result = self.multimodal_processor.ocr_processor.extract_text_from_image(image_path)
                return result["extracted_text"] if result["success"] else "OCR extraction failed"
            
            elif analysis_type == "structure":
                # Document structure analysis
                return self.multimodal_processor.multimodal_client.analyze_document_structure(image_path)
            
            else:
                # General image analysis
                prompt = f"Please analyze the content of this image in detail, with the topic: {topic}. Please provide a comprehensive description and analysis."
                return self.multimodal_processor.multimodal_client.analyze_image(image_path, prompt)
                
        except Exception as e:
            logger.error(f"❌ Image content analysis failed: {str(e)}")
            return f"Image analysis failed: {str(e)}"

    def generate_teaching_content_from_multimodal(
        self, 
        text_content: str,
        image_paths: List[str] = None,
        topic: str = ""
    ) -> str:
        """Generate teaching content based on multimodal content"""
        if not self.multimodal_processor:
            logger.warning("⚠️ Multimodal processor not initialized")
            return "Multimodal processor not initialized"
        
        try:
            return self.multimodal_processor.multimodal_client.generate_teaching_content(
                text_content=text_content,
                image_paths=image_paths or [],
                topic=topic
            )
        except Exception as e:
            logger.error(f"❌ Multimodal teaching content generation failed: {str(e)}")
            return f"Teaching content generation failed: {str(e)}"

    def get_multimodal_processing_statistics(self, results: List[Dict]) -> Dict:
        """Get multimodal processing statistics"""
        if not self.multimodal_processor:
            return {"error": "Multimodal processor not initialized"}
        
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
        """Generate lesson plan with multimodal content"""
        try:
            logger.info(f"📚 Starting multimodal lesson plan generation: {question[:50]}...")
            
            # 1. Retrieve relevant content from knowledge base
            relevant_content = []
            if self.knowledge_base and hasattr(self.knowledge_base, 'similarity_search'):
                # Use enhanced knowledge base for search
                if isinstance(self.knowledge_base, EnhancedKnowledgeBase):
                    # Search text content
                    text_docs = self.knowledge_base.similarity_search(question, k=3)
                    relevant_content.extend([doc.page_content for doc in text_docs])
                    
                    # If multimodal is enabled, search multimodal content
                    if use_multimodal:
                        multimodal_docs = self.knowledge_base.search_multimodal_content(question, k=2)
                        relevant_content.extend([doc.page_content for doc in multimodal_docs])
                        logger.info(f"🔍 Retrieved {len(multimodal_docs)} multimodal contents")
                else:
                    # Use traditional knowledge base
                    docs = self.knowledge_base.similarity_search(question, k=3)
                    relevant_content.extend([doc.page_content for doc in docs])
            
            # 2. Build enhanced input
            enhanced_inputs = {
                "question": question,
                "level": level,
                "level_score": score,
                "sub_goals": sub_goals,
                "answer": answer,
                "relevant_content": relevant_content,
                "use_multimodal": use_multimodal
            }
            
            # 3. Use multimodal client to generate content
            result = self.multimodal_client.generate(
                prompt=f"Based on the following information, generate teaching content:\nQuestion: {question}\nRelevant Content: {relevant_content}\nPlease generate detailed teaching content."
            )
            
            # 4. Add multimodal content identifier
            if use_multimodal and relevant_content:
                result_dict = {
                    "summary": result,
                    "urls": [],
                    "multimodal_content_used": True,
                    "multimodal_content_count": len([
                        content for content in relevant_content 
                        if "multimodal" in content or "image" in content or "PDF" in content
                    ])
                }
            else:
                result_dict = {
                    "summary": result,
                    "urls": [],
                    "multimodal_content_used": False,
                    "multimodal_content_count": 0
                }
            
            logger.info(f"✅ Multimodal lesson plan generation completed: use_multimodal={use_multimodal}, relevant_content={len(relevant_content)} items")
            return result_dict
            
        except Exception as e:
            logger.error(f"❌ Multimodal lesson plan generation failed: {str(e)}")
            return {
                "summary": f"Lesson plan generation failed: {str(e)}",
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
        """Integrate multimodal knowledge into teaching content"""
        if not self.knowledge_base or not use_multimodal:
            return teaching_content
        
        try:
            # Search for relevant multimodal content
            if isinstance(self.knowledge_base, EnhancedKnowledgeBase):
                multimodal_docs = self.knowledge_base.search_multimodal_content(question, k=2)
                
                if multimodal_docs:
                    # Build multimodal content supplement
                    multimodal_supplement = "\n\n## 📚 Related Multimodal Resources\n"
                    for i, doc in enumerate(multimodal_docs, 1):
                        source = doc.metadata.get("source", "Unknown Source")
                        topic = doc.metadata.get("topic", "")
                        multimodal_supplement += f"\n### Resource {i}: {source}\n"
                        if topic:
                            multimodal_supplement += f"**Topic**: {topic}\n"
                        multimodal_supplement += f"**Content**: {doc.page_content[:200]}...\n"
                    
                    # Add multimodal content to teaching content
                    enhanced_content = teaching_content + multimodal_supplement
                    logger.info(f"✅ Integrated {len(multimodal_docs)} multimodal contents into lesson plan")
                    return enhanced_content
            
            return teaching_content
            
        except Exception as e:
            logger.error(f"❌ Multimodal knowledge integration failed: {str(e)}")
            return teaching_content

    def analyze_image_with_modes(
        self,
        image_path: str,
        prompt: str = "Please describe the content of this image in detail",
        use_multimodal: bool = True
    ) -> str:
        """Analyze image using two modes"""
        try:
            if use_multimodal:
                # Multimodal mode
                return self.multimodal_client.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                    use_multimodal=True
                )
            else:
                # OCR+General GPT mode
                return self.multimodal_client.analyze_image(
                    image_path=image_path,
                    prompt=prompt,
                    use_multimodal=False
                )
        except Exception as e:
            logger.error(f"❌ Image analysis failed: {str(e)}")
            return f"Image analysis failed: {str(e)}"

    def extract_text_with_modes(
        self,
        image_path: str,
        use_multimodal: bool = True
    ) -> str:
        """Extract text using two modes"""
        try:
            return self.multimodal_client.extract_text_from_image(
                image_path=image_path,
                use_multimodal=use_multimodal
            )
        except Exception as e:
            logger.error(f"❌ Text extraction failed: {str(e)}")
            return f"Text extraction failed: {str(e)}"

    def get_knowledge_base_statistics(self) -> Dict:
        """Get knowledge base statistics"""
        if not self.knowledge_base:
            return {"error": "Knowledge base not initialized"}
        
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
        prompt: str = "Please describe the content of this image in detail",
        preferred_mode: str = "auto"
    ) -> Dict:
        """Analyze image by selecting processing mode based on configuration"""
        try:
            def _is_failure(text: str) -> bool:
                if not isinstance(text, str):
                    return False
                lowered = text.lower()
                return (
                    text.startswith("Image analysis failed") or
                    text.startswith("Fallback analysis failed") or
                    text.startswith("Multimodal OCR extraction failed") or
                    "failed" in lowered or
                    "error" in lowered or
                    "500" in lowered
                )

            if not hasattr(self, 'processing_modes'):
                # If not configured, use default multimodal mode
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
            
            # Select mode based on preference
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
                # Use OCRProcessor for local OCR, then analyze with fallback LLM
                extracted = ""
                try:
                    if self.multimodal_processor and self.multimodal_processor.ocr_processor:
                        ocr_res = self.multimodal_processor.ocr_processor.extract_text_from_image(image_path)
                        if isinstance(ocr_res, dict) and ocr_res.get("success"):
                            extracted = ocr_res.get("extracted_text", "")
                except Exception as _:
                    extracted = ""
                if not extracted:
                    # Fallback: try multimodal OCR once (if available)
                    try:
                        extracted = self.multimodal_client.extract_text_from_image(image_path, use_multimodal=False)
                    except Exception as _:
                        extracted = ""
                if self.multimodal_client.fallback_llm and extracted:
                    analysis_prompt = f"Based on the following OCR text, please complete the analysis:\n\n{extracted}\n\nAnalysis requirements: {prompt}\n\nPlease provide clear, structured results."
                    result = self.multimodal_client.fallback_llm.generate(analysis_prompt)
                else:
                    result = extracted or ""
                return {
                    "result": result,
                    "mode_used": "ocr_gpt",
                    "success": bool(result) and not _is_failure(result)
                }
            elif preferred_mode == "auto":
                # Auto-select: prioritize multimodal, fallback to OCR+GPT on failure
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
                    # If determined to be a failure, continue to try OCR+GPT
                    logger.warning("Multimodal mode returned failure content, attempting OCR+GPT mode...")
                except Exception as e:
                    logger.warning(f"Multimodal mode failed, attempting OCR+GPT mode: {str(e)}")
                # Whether it's failure content or an exception, attempt OCR+GPT fallback
                if ocr_gpt_mode.get("enabled", True):
                    # Same as explicit ocr_gpt branch: local OCR -> fallback LLM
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
                        analysis_prompt = f"Based on the following OCR text, please complete the analysis:\n\n{extracted}\n\nAnalysis requirements: {prompt}\n\nPlease provide clear, structured results."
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
                        "result": "Multimodal failed and OCR+GPT fallback not enabled",
                        "mode_used": "multimodal",
                        "success": False
                    }
            else:
                raise ValueError(f"Unsupported processing mode: {preferred_mode}")
                
        except Exception as e:
            logger.error(f"❌ Image analysis failed: {str(e)}")
            return {
                "result": f"Analysis failed: {str(e)}",
                "mode_used": "none",
                "success": False,
                "error": str(e)
            }
    
    def extract_text_with_configured_mode(
        self,
        image_path: str,
        preferred_mode: str = "auto"
    ) -> Dict:
        """Extract text by selecting processing mode based on configuration"""
        try:
            def _is_failure(text: str) -> bool:
                if not isinstance(text, str):
                    return False
                lowered = text.lower()
                return (
                    text.startswith("Image analysis failed") or
                    text.startswith("Fallback analysis failed") or
                    text.startswith("Multimodal OCR extraction failed") or
                    "failed" in lowered or
                    "error" in lowered or
                    "500" in lowered
                )
            if not hasattr(self, 'processing_modes'):
                # If not configured, use default multimodal mode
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
            
            # Select mode based on preference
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
                # Auto-select: prioritize multimodal, fallback to OCR+GPT on failure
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
                    logger.warning("Multimodal OCR returned failure content, attempting OCR+GPT mode...")
                except Exception as e:
                    logger.warning(f"Multimodal OCR failed, attempting OCR+GPT mode: {str(e)}")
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
                raise ValueError(f"Unsupported processing mode: {preferred_mode}")
                
        except Exception as e:
            logger.error(f"❌ Text extraction failed: {str(e)}")
            return {
                "result": f"Extraction failed: {str(e)}",
                "mode_used": "none",
                "success": False,
                "error": str(e)
            }
