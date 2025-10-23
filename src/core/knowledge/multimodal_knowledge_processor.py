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
    """Multimodal knowledge processor integrating text, images, PDFs and other knowledge sources"""
    
    def __init__(
        self,
        multimodal_client: MultimodalClient,
        knowledge_base: Optional[KnowledgeBase] = None,
        ocr_processor: Optional[OCRProcessor] = None,
        pdf_processor: Optional[PDFProcessor] = None
    ):
        self.multimodal_client = multimodal_client
        self.knowledge_base = knowledge_base
        
        # Initialize processors
        self.ocr_processor = ocr_processor or OCRProcessor(multimodal_client)
        self.pdf_processor = pdf_processor or PDFProcessor(multimodal_client)
        
        # Supported file formats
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
        """Process a single file, extract and summarize knowledge"""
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
            
            logger.info(f"📄 Starting file processing: {file_path.name}")
            
            # Process based on file type
            if file_ext in self.supported_formats['text']:
                result = self._process_text_file(file_path, topic, generate_summary)
            elif file_ext in self.supported_formats['image']:
                result = self._process_image_file(file_path, topic, generate_summary)
            elif file_ext in self.supported_formats['pdf']:
                result = self._process_pdf_file(file_path, topic, generate_summary)
            else:
                raise ValueError(f"Unsupported file format: {file_ext}")
            
            # Add to knowledge base
            if add_to_knowledge_base and self.knowledge_base and result["success"]:
                self._add_to_knowledge_base(result, topic)
            
            logger.info(f"✅ File processing completed: {file_path.name}")
            return result
            
        except Exception as e:
            logger.error(f"❌ File processing failed {file_path}: {str(e)}")
            return {
                "file_path": str(file_path),
                "file_type": "unknown",
                "extracted_content": "",
                "summary": "",
                "success": False,
                "error": str(e)
            }
    
    def _get_file_type(self, file_ext: str) -> str:
        """Get file type"""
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
        """Process text file"""
        try:
            # Read text content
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
            
            # Generate summary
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
        """Process image file"""
        try:
            # Use OCR to extract text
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
            
            # Generate summary
            if generate_summary and result["extracted_content"].strip():
                # Use multimodal model to analyze image
                image_analysis = self.multimodal_client.analyze_image(
                    str(file_path),
                    f"Please analyze the content of this image, with the theme: {topic}. Please provide a detailed knowledge summary."
                )
                
                # Combine OCR text and image analysis
                combined_content = f"OCR extracted text:\n{result['extracted_content']}\n\nImage analysis:\n{image_analysis}"
                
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
        """Process PDF file"""
        try:
            # Comprehensive PDF processing
            pdf_result = self.pdf_processor.process_pdf_comprehensive(str(file_path))
            
            # Integrate all content
            all_content = []
            
            # Add text content
            if pdf_result["text_extraction"]["success"]:
                all_content.append(f"PDF text content:\n{pdf_result['text_extraction']['extracted_text']}")
            
            # Add table content
            if pdf_result["table_extraction"] and pdf_result["table_extraction"]["success"]:
                table_texts = [table["table_text"] for table in pdf_result["table_extraction"]["extracted_tables"]]
                if table_texts:
                    all_content.append(f"PDF table content:\n" + "\n\n".join(table_texts))
            
            # Process extracted images
            image_paths = []
            if pdf_result["image_extraction"] and pdf_result["image_extraction"]["success"]:
                image_paths = [img["image_path"] for img in pdf_result["image_extraction"]["extracted_images"]]
                
                # Perform OCR on each image
                for img_path in image_paths:
                    ocr_result = self.ocr_processor.extract_text_from_image(img_path)
                    if ocr_result["success"]:
                        all_content.append(f"Image text content:\n{ocr_result['extracted_text']}")
            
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
            
            # Generate summary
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
        """Add processing results to knowledge base"""
        try:
            if not result["success"] or not result["extracted_content"].strip():
                return
            
            # Create document
            metadata = {
                "source": result["file_path"],
                "file_type": result["file_type"],
                "topic": topic,
                "processing_timestamp": str(Path(result["file_path"]).stat().st_mtime)
            }
            
            # Add additional metadata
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
            
            # Use summary or original content
            content = result["summary"] if result["summary"] else result["extracted_content"]
            
            document = Document(
                page_content=content,
                metadata=metadata
            )
            
            # Add to knowledge base
            self.knowledge_base.add_document(content)
            
            logger.info(f"✅ Knowledge added to knowledge base: {result['file_path']}")
            
        except Exception as e:
            logger.warning(f"⚠️ Failed to add to knowledge base: {str(e)}")
    
    def process_directory(
        self, 
        directory_path: str,
        topic: str = "",
        recursive: bool = True,
        generate_summary: bool = True,
        add_to_knowledge_base: bool = True
    ) -> Dict[str, Any]:
        """Batch process files in directory"""
        try:
            directory = Path(directory_path)
            if not directory.exists():
                raise FileNotFoundError(f"Directory not found: {directory_path}")
            
            # Find all supported files
            all_files = []
            pattern = "**/*" if recursive else "*"
            
            for file_type, extensions in self.supported_formats.items():
                for ext in extensions:
                    all_files.extend(directory.glob(f"{pattern}{ext}"))
                    all_files.extend(directory.glob(f"{pattern}{ext.upper()}"))
            
            file_paths = [str(f) for f in all_files]
            
            logger.info(f"📁 Starting batch processing directory: {directory_path} ({len(file_paths)} files)")
            
            results = {
                "directory_path": directory_path,
                "total_files": len(file_paths),
                "processed_files": [],
                "successful_count": 0,
                "failed_count": 0,
                "success": False
            }
            
            # Process each file
            for i, file_path in enumerate(file_paths, 1):
                logger.info(f"🔄 Processing {i}/{len(file_paths)}: {Path(file_path).name}")
                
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
            
            logger.info(f"✅ Directory processing completed: {results['successful_count']}/{results['total_files']} successful")
            return results
            
        except Exception as e:
            logger.error(f"❌ Directory processing failed {directory_path}: {str(e)}")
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
        """Get processing statistics"""
        stats = {
            "total_files": len(results),
            "successful_files": sum(1 for r in results if r["success"]),
            "failed_files": sum(1 for r in results if not r["success"]),
            "file_types": {},
            "total_content_length": 0,
            "files_with_summaries": 0
        }
        
        for result in results:
            # Count file types
            file_type = result.get("file_type", "unknown")
            stats["file_types"][file_type] = stats["file_types"].get(file_type, 0) + 1
            
            # Count content length
            if result["success"] and result["extracted_content"]:
                stats["total_content_length"] += len(result["extracted_content"])
            
            # Count files with summaries
            if result.get("summary"):
                stats["files_with_summaries"] += 1
        
        stats["success_rate"] = stats["successful_files"] / stats["total_files"] if stats["total_files"] > 0 else 0
        
        return stats
