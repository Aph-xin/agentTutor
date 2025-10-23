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
    """PDF processor supporting text and image extraction"""
    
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
        """Extract text from PDF"""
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
            
            # Determine page range
            if page_range:
                start_page, end_page = page_range
                pages = range(max(0, start_page), min(len(doc), end_page + 1))
            else:
                pages = range(len(doc))
            
            logger.info(f"📄 Starting PDF text extraction: {pdf_path} ({len(pages)} pages)")
            
            all_text = []
            for page_num in pages:
                page = doc[page_num]
                page_text = page.get_text()
                
                if page_text.strip():
                    all_text.append(f"=== Page {page_num + 1} ===\n{page_text}")
                    result["page_texts"].append({
                        "page_number": page_num + 1,
                        "text": page_text,
                        "char_count": len(page_text)
                    })
            
            result["extracted_text"] = "\n\n".join(all_text)
            result["success"] = len(result["extracted_text"]) > 0
            
            doc.close()
            
            logger.info(f"✅ PDF text extraction completed: {len(result['extracted_text'])} characters")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF text extraction failed {pdf_path}: {str(e)}")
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
        """Extract images from PDF"""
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
            
            # Determine page range
            if page_range:
                start_page, end_page = page_range
                pages = range(max(0, start_page), min(len(doc), end_page + 1))
            else:
                pages = range(len(doc))
            
            logger.info(f"🖼️ Starting PDF image extraction: {pdf_path}")
            
            image_count = 0
            for page_num in pages:
                page = doc[page_num]
                image_list = page.get_images()
                
                for img_index, img in enumerate(image_list):
                    try:
                        # Get image data
                        xref = img[0]
                        pix = fitz.Pixmap(doc, xref)
                        
                        # Check image size
                        if pix.width < min_size[0] or pix.height < min_size[1]:
                            pix = None
                            continue
                        
                        # Save image
                        image_filename = f"{Path(pdf_path).stem}_page{page_num + 1}_img{img_index + 1}.png"
                        image_path = self.image_output_dir / image_filename
                        
                        if pix.n - pix.alpha < 4:  # GRAY or RGB
                            pix.save(str(image_path))
                        else:  # CMYK: convert to RGB first
                            pix1 = fitz.Pixmap(fitz.csRGB, pix)
                            pix1.save(str(image_path))
                            pix1 = None
                        
                        pix = None
                        
                        # Record image information
                        result["extracted_images"].append({
                            "page_number": page_num + 1,
                            "image_index": img_index + 1,
                            "image_path": str(image_path),
                            "filename": image_filename
                        })
                        
                        image_count += 1
                        logger.info(f"📷 Extracted image: {image_filename}")
                        
                    except Exception as e:
                        logger.warning(f"⚠️ Image extraction failed (page {page_num + 1}, image {img_index + 1}): {str(e)}")
                        continue
            
            result["success"] = image_count > 0
            doc.close()
            
            logger.info(f"✅ PDF image extraction completed: {image_count} images")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF image extraction failed {pdf_path}: {str(e)}")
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
        """Extract tables from PDF"""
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
            
            # Determine page range
            if page_range:
                start_page, end_page = page_range
                pages = range(max(0, start_page), min(len(doc), end_page + 1))
            else:
                pages = range(len(doc))
            
            logger.info(f"📊 Starting PDF table extraction: {pdf_path}")
            
            table_count = 0
            for page_num in pages:
                page = doc[page_num]
                
                # Find tables
                tables = page.find_tables()
                
                for table_index, table in enumerate(tables):
                    try:
                        # Extract table data
                        table_data = table.extract()
                        
                        if table_data and len(table_data) > 1:  # Ensure there is data and more than one row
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
                            logger.info(f"📊 Extracted table: page {page_num + 1}, table {table_index + 1} ({len(table_data)} rows)")
                    
                    except Exception as e:
                        logger.warning(f"⚠️ Table extraction failed (page {page_num + 1}, table {table_index + 1}): {str(e)}")
                        continue
            
            result["success"] = table_count > 0
            doc.close()
            
            logger.info(f"✅ PDF table extraction completed: {table_count} tables")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF table extraction failed {pdf_path}: {str(e)}")
            return {
                "file_path": pdf_path,
                "extracted_tables": [],
                "success": False,
                "error": str(e)
            }
    
    def _format_table_data(self, table_data: List[List[str]]) -> str:
        """Format table data as text"""
        if not table_data:
            return ""
        
        # Calculate maximum width for each column
        col_widths = []
        for col in range(len(table_data[0])):
            max_width = max(len(str(row[col])) for row in table_data if col < len(row))
            col_widths.append(max_width)
        
        # Format table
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
        """Comprehensive PDF processing, extracting text, images and tables"""
        # Use instance settings or parameter settings
        extract_images = extract_images if extract_images is not None else self.extract_images
        extract_tables = extract_tables if extract_tables is not None else self.extract_tables
        
        logger.info(f"📚 Starting comprehensive PDF processing: {pdf_path}")
        
        result = {
            "file_path": pdf_path,
            "text_extraction": None,
            "image_extraction": None,
            "table_extraction": None,
            "success": False,
            "error": None
        }
        
        try:
            # Extract text
            result["text_extraction"] = self.extract_text_from_pdf(pdf_path, page_range)
            
            # Extract images
            if extract_images:
                result["image_extraction"] = self.extract_images_from_pdf(pdf_path, page_range)
            
            # Extract tables
            if extract_tables:
                result["table_extraction"] = self.extract_tables_from_pdf(pdf_path, page_range)
            
            # Determine overall success
            result["success"] = (
                result["text_extraction"]["success"] or
                (result["image_extraction"] and result["image_extraction"]["success"]) or
                (result["table_extraction"] and result["table_extraction"]["success"])
            )
            
            logger.info(f"✅ PDF comprehensive processing completed: {pdf_path}")
            return result
            
        except Exception as e:
            logger.error(f"❌ PDF comprehensive processing failed {pdf_path}: {str(e)}")
            result["error"] = str(e)
            return result
    
    def get_pdf_metadata(self, pdf_path: str) -> Dict[str, Any]:
        """Get PDF metadata"""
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
            logger.error(f"Failed to get PDF metadata {pdf_path}: {str(e)}")
            return {"file_path": pdf_path, "success": False, "error": str(e)}
