from typing import List, Dict, Optional, Any, Union
import os
import logging
from pathlib import Path
from src.llm.multimodal import MultimodalClient
from src.core.knowledge.ocr_processor import OCRProcessor
from src.core.knowledge.pdf_processor import PDFProcessor
from src.core.knowledge.knowledge_base import KnowledgeBase
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

class MultimodalKnowledgeProcessor:
    """多模态知识处理器，整合文本、图片、PDF等多种知识源"""
    
    def __init__(
        self,
        multimodal_client: MultimodalClient,
        knowledge_base: Optional[KnowledgeBase] = None,
        ocr_processor: Optional[OCRProcessor] = None,
        pdf_processor: Optional[PDFProcessor] = None
    ):
        self.multimodal_client = multimodal_client
        self.knowledge_base = knowledge_base
        
        # 初始化处理器
        self.ocr_processor = ocr_processor or OCRProcessor(multimodal_client)
        self.pdf_processor = pdf_processor or PDFProcessor(multimodal_client)
        
        # 支持的文件格式
        self.supported_formats = {
            'text': ['.txt', '.md', '.rst', '.py', '.js', '.html', '.css'],
            'image': ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp'],
            'pdf': ['.pdf'],
            'document': ['.docx', '.doc', '.rtf']
        }
    
    def process_file(
        self, 
        file_path: str,
        topic: str = "",
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict[str, Any]:
        """处理单个文件，提取和总结知识"""
        try:
            file_path = Path(file_path)
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")
            
            file_ext = file_path.suffix.lower()
            result = {
                "file_path": str(file_path),
                "file_type": self._get_file_type(file_ext),
                "extracted_content": "",
                "summary": "",
                "success": False,
                "error": None
            }
            
            logger.info(f"📄 开始处理文件: {file_path.name}")
            
            # 根据文件类型处理
            if file_ext in self.supported_formats['text']:
                result = self._process_text_file(file_path, topic, generate_summary)
            elif file_ext in self.supported_formats['image']:
                result = self._process_image_file(file_path, topic, generate_summary)
            elif file_ext in self.supported_formats['pdf']:
                result = self._process_pdf_file(file_path, topic, generate_summary)
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")
            
            # 添加到知识库
            if add_to_knowledge_base and self.knowledge_base and result["success"]:
                self._add_to_knowledge_base(result, topic)
            
            logger.info(f"✅ 文件处理完成: {file_path.name}")
            return result
            
        except Exception as e:
            logger.error(f"❌ 文件处理失败 {file_path}: {str(e)}")
            return {
                "file_path": str(file_path),
                "file_type": "unknown",
                "extracted_content": "",
                "summary": "",
                "success": False,
                "error": str(e)
            }
    
    def _get_file_type(self, file_ext: str) -> str:
        """获取文件类型"""
        for file_type, extensions in self.supported_formats.items():
            if file_ext in extensions:
                return file_type
        return "unknown"
    
    def _process_text_file(
        self, 
        file_path: Path, 
        topic: str, 
        generate_summary: bool
    ) -> Dict[str, Any]:
        """处理文本文件"""
        try:
            # 读取文本内容
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            result = {
                "file_path": str(file_path),
                "file_type": "text",
                "extracted_content": content,
                "summary": "",
                "success": True,
                "error": None
            }
            
            # 生成总结
            if generate_summary and content.strip():
                summary = self.multimodal_client.generate_teaching_content(
                    text_content=content,
                    topic=topic
                )
                result["summary"] = summary
            
            return result
            
        except Exception as e:
            return {
                "file_path": str(file_path),
                "file_type": "text",
                "extracted_content": "",
                "summary": "",
                "success": False,
                "error": str(e)
            }
    
    def _process_image_file(
        self, 
        file_path: Path, 
        topic: str, 
        generate_summary: bool
    ) -> Dict[str, Any]:
        """处理图片文件"""
        try:
            # 使用OCR提取文字
            ocr_result = self.ocr_processor.extract_text_from_image(str(file_path))
            
            result = {
                "file_path": str(file_path),
                "file_type": "image",
                "extracted_content": ocr_result["extracted_text"],
                "summary": "",
                "ocr_confidence": ocr_result["confidence"],
                "success": ocr_result["success"],
                "error": ocr_result["error"]
            }
            
            # 生成总结
            if generate_summary and result["extracted_content"].strip():
                # 使用多模态模型分析图片
                image_analysis = self.multimodal_client.analyze_image(
                    str(file_path),
                    f"请分析这张图片的内容，主题是：{topic}。请提供详细的知识总结。"
                )
                
                # 结合OCR文字和图片分析
                combined_content = f"OCR提取文字：\n{result['extracted_content']}\n\n图片分析：\n{image_analysis}"
                
                summary = self.multimodal_client.generate_teaching_content(
                    text_content=combined_content,
                    image_paths=[str(file_path)],
                    topic=topic
                )
                result["summary"] = summary
            
            return result
            
        except Exception as e:
            return {
                "file_path": str(file_path),
                "file_type": "image",
                "extracted_content": "",
                "summary": "",
                "success": False,
                "error": str(e)
            }
    
    def _process_pdf_file(
        self, 
        file_path: Path, 
        topic: str, 
        generate_summary: bool
    ) -> Dict[str, Any]:
        """处理PDF文件"""
        try:
            # 综合处理PDF
            pdf_result = self.pdf_processor.process_pdf_comprehensive(str(file_path))
            
            # 整合所有内容
            all_content = []
            
            # 添加文本内容
            if pdf_result["text_extraction"]["success"]:
                all_content.append(f"PDF文本内容：\n{pdf_result['text_extraction']['extracted_text']}")
            
            # 添加表格内容
            if pdf_result["table_extraction"] and pdf_result["table_extraction"]["success"]:
                table_texts = [table["table_text"] for table in pdf_result["table_extraction"]["extracted_tables"]]
                if table_texts:
                    all_content.append(f"PDF表格内容：\n" + "\n\n".join(table_texts))
            
            # 处理提取的图片
            image_paths = []
            if pdf_result["image_extraction"] and pdf_result["image_extraction"]["success"]:
                image_paths = [img["image_path"] for img in pdf_result["image_extraction"]["extracted_images"]]
                
                # 对每个图片进行OCR
                for img_path in image_paths:
                    ocr_result = self.ocr_processor.extract_text_from_image(img_path)
                    if ocr_result["success"]:
                        all_content.append(f"图片文字内容：\n{ocr_result['extracted_text']}")
            
            combined_content = "\n\n".join(all_content)
            
            result = {
                "file_path": str(file_path),
                "file_type": "pdf",
                "extracted_content": combined_content,
                "summary": "",
                "pdf_metadata": pdf_result,
                "success": len(combined_content) > 0,
                "error": None
            }
            
            # 生成总结
            if generate_summary and result["extracted_content"].strip():
                summary = self.multimodal_client.generate_teaching_content(
                    text_content=combined_content,
                    image_paths=image_paths,
                    topic=topic
                )
                result["summary"] = summary
            
            return result
            
        except Exception as e:
            return {
                "file_path": str(file_path),
                "file_type": "pdf",
                "extracted_content": "",
                "summary": "",
                "success": False,
                "error": str(e)
            }
    
    def _add_to_knowledge_base(self, result: Dict[str, Any], topic: str) -> None:
        """将处理结果添加到知识库"""
        try:
            if not result["success"] or not result["extracted_content"].strip():
                return
            
            # 创建文档
            metadata = {
                "source": result["file_path"],
                "file_type": result["file_type"],
                "topic": topic,
                "processing_timestamp": str(Path(result["file_path"]).stat().st_mtime)
            }
            
            # 添加额外元数据
            if result["file_type"] == "image" and "ocr_confidence" in result:
                metadata["ocr_confidence"] = result["ocr_confidence"]
            
            if result["file_type"] == "pdf" and "pdf_metadata" in result:
                pdf_meta = result["pdf_metadata"]
                if pdf_meta.get("text_extraction"):
                    metadata["pdf_pages"] = pdf_meta["text_extraction"].get("total_pages", 0)
                if pdf_meta.get("image_extraction"):
                    metadata["extracted_images"] = len(pdf_meta["image_extraction"].get("extracted_images", []))
                if pdf_meta.get("table_extraction"):
                    metadata["extracted_tables"] = len(pdf_meta["table_extraction"].get("extracted_tables", []))
            
            # 使用总结或原始内容
            content = result["summary"] if result["summary"] else result["extracted_content"]
            
            document = Document(
                page_content=content,
                metadata=metadata
            )
            
            # 添加到知识库
            self.knowledge_base.add_document(content)
            
            logger.info(f"✅ 知识已添加到知识库: {result['file_path']}")
            
        except Exception as e:
            logger.warning(f"⚠️ 添加到知识库失败: {str(e)}")
    
    def process_directory(
        self, 
        directory_path: str,
        topic: str = "",
        recursive: bool = True,
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict[str, Any]:
        """批量处理目录中的文件"""
        try:
            directory = Path(directory_path)
            if not directory.exists():
                raise FileNotFoundError(f"Directory not found: {directory_path}")
            
            # 查找所有支持的文件
            all_files = []
            pattern = "**/*" if recursive else "*"
            
            for file_type, extensions in self.supported_formats.items():
                for ext in extensions:
                    all_files.extend(directory.glob(f"{pattern}{ext}"))
                    all_files.extend(directory.glob(f"{pattern}{ext.upper()}"))
            
            file_paths = [str(f) for f in all_files]
            
            logger.info(f"📁 开始批量处理目录: {directory_path} ({len(file_paths)} 个文件)")
            
            results = {
                "directory_path": directory_path,
                "total_files": len(file_paths),
                "processed_files": [],
                "successful_count": 0,
                "failed_count": 0,
                "success": False
            }
            
            # 处理每个文件
            for i, file_path in enumerate(file_paths, 1):
                logger.info(f"🔄 处理 {i}/{len(file_paths)}: {Path(file_path).name}")
                
                result = self.process_file(
                    file_path, 
                    topic, 
                    generate_summary, 
                    add_to_knowledge_base
                )
                
                results["processed_files"].append(result)
                
                if result["success"]:
                    results["successful_count"] += 1
                else:
                    results["failed_count"] += 1
            
            results["success"] = results["successful_count"] > 0
            
            logger.info(f"✅ 目录处理完成: {results['successful_count']}/{results['total_files']} 成功")
            return results
            
        except Exception as e:
            logger.error(f"❌ 目录处理失败 {directory_path}: {str(e)}")
            return {
                "directory_path": directory_path,
                "total_files": 0,
                "processed_files": [],
                "successful_count": 0,
                "failed_count": 0,
                "success": False,
                "error": str(e)
            }
    
    def get_processing_statistics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """获取处理统计信息"""
        stats = {
            "total_files": len(results),
            "successful_files": sum(1 for r in results if r["success"]),
            "failed_files": sum(1 for r in results if not r["success"]),
            "file_types": {},
            "total_content_length": 0,
            "files_with_summaries": 0
        }
        
        for result in results:
            # 统计文件类型
            file_type = result.get("file_type", "unknown")
            stats["file_types"][file_type] = stats["file_types"].get(file_type, 0) + 1
            
            # 统计内容长度
            if result["success"] and result["extracted_content"]:
                stats["total_content_length"] += len(result["extracted_content"])
            
            # 统计有总结的文件
            if result.get("summary"):
                stats["files_with_summaries"] += 1
        
        stats["success_rate"] = stats["successful_files"] / stats["total_files"] if stats["total_files"] > 0 else 0
        
        return stats
