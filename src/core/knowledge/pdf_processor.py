from typing import List, Dict, Optional, Any, Tuple
import os
import logging
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image
import io
from src.llm.multimodal import MultimodalClient

logger = logging.getLogger(__name__)

class PDFProcessor:
    """PDF处理器，支持文本和图片提取"""
    
    def __init__(
        self, 
        multimodal_client: Optional[MultimodalClient] = None,
        extract_images: bool = True,
        extract_tables: bool = True,
        image_output_dir: str = "./data/extracted_images"
    ):
        self.multimodal_client = multimodal_client
        self.extract_images = extract_images
        self.extract_tables = extract_tables
        self.image_output_dir = Path(image_output_dir)
        self.image_output_dir.mkdir(parents=True, exist_ok=True)
    
    def extract_text_from_pdf(
        self, 
        pdf_path: str,
        page_range: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        """从PDF中提取文本"""
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            doc = fitz.open(pdf_path)
            result = {
                "file_path": pdf_path,
                "total_pages": len(doc),
                "extracted_text": "",
                "page_texts": [],
                "success": False,
                "error": None
            }
            
            # 确定页面范围
            if page_range:
                start_page, end_page = page_range
                pages = range(max(0, start_page), min(len(doc), end_page + 1))
            else:
                pages = range(len(doc))
            
            logger.info(f"📄 开始提取PDF文本: {pdf_path} (页面 {len(pages)})")
            
            all_text = []
            for page_num in pages:
                page = doc[page_num]
                page_text = page.get_text()
                
                if page_text.strip():
                    all_text.append(f"=== 第 {page_num + 1} 页 ===\n{page_text}")
                    result["page_texts"].append({
                        "page_number": page_num + 1,
                        "text": page_text,
                        "char_count": len(page_text)
                    })
            
            result["extracted_text"] = "\n\n".join(all_text)
            result["success"] = len(result["extracted_text"]) > 0
            
            doc.close()
            
            logger.info(f"✅ PDF文本提取完成: {len(result['extracted_text'])} 字符")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF文本提取失败 {pdf_path}: {str(e)}")
            return {
                "file_path": pdf_path,
                "extracted_text": "",
                "page_texts": [],
                "success": False,
                "error": str(e)
            }
    
    def extract_images_from_pdf(
        self, 
        pdf_path: str,
        page_range: Optional[Tuple[int, int]] = None,
        min_size: Tuple[int, int] = (100, 100)
    ) -> Dict[str, Any]:
        """从PDF中提取图片"""
        if not self.extract_images:
            return {"file_path": pdf_path, "extracted_images": [], "success": True}
        
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            doc = fitz.open(pdf_path)
            result = {
                "file_path": pdf_path,
                "extracted_images": [],
                "success": False,
                "error": None
            }
            
            # 确定页面范围
            if page_range:
                start_page, end_page = page_range
                pages = range(max(0, start_page), min(len(doc), end_page + 1))
            else:
                pages = range(len(doc))
            
            logger.info(f"🖼️ 开始提取PDF图片: {pdf_path}")
            
            image_count = 0
            for page_num in pages:
                page = doc[page_num]
                image_list = page.get_images()
                
                for img_index, img in enumerate(image_list):
                    try:
                        # 获取图片数据
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        # 检查图片大小
                        if pix.width < min_size[0] or pix.height < min_size[1]:
                            pix = None
                            continue
                        
                        # 保存图片
                        image_filename = f"{Path(pdf_path).stem}_page{page_num + 1}_img{img_index + 1}.png"
                        image_path = self.image_output_dir / image_filename
                        
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            pix.save(str(image_path))
                        else:  # CMYK: convert to RGB first
                            pix1 = fitz.Pixmap(fitz.csRGB, pix)
                            pix1.save(str(image_path))
                            pix1 = None
                        
                        pix = None
                        
                        # 记录图片信息
                        result["extracted_images"].append({
                            "page_number": page_num + 1,
                            "image_index": img_index + 1,
                            "image_path": str(image_path),
                            "filename": image_filename
                        })
                        
                        image_count += 1
                        logger.info(f"📷 提取图片: {image_filename}")
                        
                    except Exception as e:
                        logger.warning(f"⚠️ 提取图片失败 (页面 {page_num + 1}, 图片 {img_index + 1}): {str(e)}")
                        continue
            
            result["success"] = image_count > 0
            doc.close()
            
            logger.info(f"✅ PDF图片提取完成: {image_count} 个图片")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF图片提取失败 {pdf_path}: {str(e)}")
            return {
                "file_path": pdf_path,
                "extracted_images": [],
                "success": False,
                "error": str(e)
            }
    
    def extract_tables_from_pdf(
        self, 
        pdf_path: str,
        page_range: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        """从PDF中提取表格"""
        if not self.extract_tables:
            return {"file_path": pdf_path, "extracted_tables": [], "success": True}
        
        try:
            if not os.path.exists(pdf_path):
                raise FileNotFoundError(f"PDF file not found: {pdf_path}")
            
            doc = fitz.open(pdf_path)
            result = {
                "file_path": pdf_path,
                "extracted_tables": [],
                "success": False,
                "error": None
            }
            
            # 确定页面范围
            if page_range:
                start_page, end_page = page_range
                pages = range(max(0, start_page), min(len(doc), end_page + 1))
            else:
                pages = range(len(doc))
            
            logger.info(f"📊 开始提取PDF表格: {pdf_path}")
            
            table_count = 0
            for page_num in pages:
                page = doc[page_num]
                
                # 查找表格
                tables = page.find_tables()
                
                for table_index, table in enumerate(tables):
                    try:
                        # 提取表格数据
                        table_data = table.extract()
                        
                        if table_data and len(table_data) > 1:  # 确保有数据且不只一行
                            table_text = self._format_table_data(table_data)
                            
                            result["extracted_tables"].append({
                                "page_number": page_num + 1,
                                "table_index": table_index + 1,
                                "table_data": table_data,
                                "table_text": table_text,
                                "rows": len(table_data),
                                "cols": len(table_data[0]) if table_data else 0
                            })
                            
                            table_count += 1
                            logger.info(f"📊 提取表格: 页面 {page_num + 1}, 表格 {table_index + 1} ({len(table_data)} 行)")
                    
                    except Exception as e:
                        logger.warning(f"⚠️ 提取表格失败 (页面 {page_num + 1}, 表格 {table_index + 1}): {str(e)}")
                        continue
            
            result["success"] = table_count > 0
            doc.close()
            
            logger.info(f"✅ PDF表格提取完成: {table_count} 个表格")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF表格提取失败 {pdf_path}: {str(e)}")
            return {
                "file_path": pdf_path,
                "extracted_tables": [],
                "success": False,
                "error": str(e)
            }
    
    def _format_table_data(self, table_data: List[List[str]]) -> str:
        """格式化表格数据为文本"""
        if not table_data:
            return ""
        
        # 计算每列的最大宽度
        col_widths = []
        for col in range(len(table_data[0])):
            max_width = max(len(str(row[col])) for row in table_data if col < len(row))
            col_widths.append(max_width)
        
        # 格式化表格
        formatted_lines = []
        for row in table_data:
            formatted_row = []
            for col, cell in enumerate(row):
                if col < len(col_widths):
                    formatted_cell = str(cell).ljust(col_widths[col])
                    formatted_row.append(formatted_cell)
            formatted_lines.append(" | ".join(formatted_row))
        
        return "\n".join(formatted_lines)
    
    def process_pdf_comprehensive(
        self, 
        pdf_path: str,
        page_range: Optional[Tuple[int, int]] = None,
        extract_images: bool = None,
        extract_tables: bool = None
    ) -> Dict[str, Any]:
        """综合处理PDF，提取文本、图片和表格"""
        # 使用实例设置或参数设置
        extract_images = extract_images if extract_images is not None else self.extract_images
        extract_tables = extract_tables if extract_tables is not None else self.extract_tables
        
        logger.info(f"📚 开始综合处理PDF: {pdf_path}")
        
        result = {
            "file_path": pdf_path,
            "text_extraction": None,
            "image_extraction": None,
            "table_extraction": None,
            "success": False,
            "error": None
        }
        
        try:
            # 提取文本
            result["text_extraction"] = self.extract_text_from_pdf(pdf_path, page_range)
            
            # 提取图片
            if extract_images:
                result["image_extraction"] = self.extract_images_from_pdf(pdf_path, page_range)
            
            # 提取表格
            if extract_tables:
                result["table_extraction"] = self.extract_tables_from_pdf(pdf_path, page_range)
            
            # 判断整体成功
            result["success"] = (
                result["text_extraction"]["success"] or
                (result["image_extraction"] and result["image_extraction"]["success"]) or
                (result["table_extraction"] and result["table_extraction"]["success"])
            )
            
            logger.info(f"✅ PDF综合处理完成: {pdf_path}")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF综合处理失败 {pdf_path}: {str(e)}")
            result["error"] = str(e)
            return result
    
    def get_pdf_metadata(self, pdf_path: str) -> Dict[str, Any]:
        """获取PDF元数据"""
        try:
            doc = fitz.open(pdf_path)
            metadata = doc.metadata
            result = {
                "file_path": pdf_path,
                "title": metadata.get("title", ""),
                "author": metadata.get("author", ""),
                "subject": metadata.get("subject", ""),
                "creator": metadata.get("creator", ""),
                "producer": metadata.get("producer", ""),
                "creation_date": metadata.get("creationDate", ""),
                "modification_date": metadata.get("modDate", ""),
                "total_pages": len(doc),
                "success": True
            }
            doc.close()
            return result
        except Exception as e:
            logger.error(f"获取PDF元数据失败 {pdf_path}: {str(e)}")
            return {"file_path": pdf_path, "success": False, "error": str(e)}
