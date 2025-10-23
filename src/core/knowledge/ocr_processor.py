from typing import List, Dict, Optional, Any
import os
import logging
from pathlib import Path
from PIL import Image
import pytesseract
from src.llm.multimodal import MultimodalClient

logger = logging.getLogger(__name__)

class OCRProcessor:
    """OCR processor supporting text extraction from multiple image formats"""
    
    def __init__(
        self, 
        multimodal_client: Optional[MultimodalClient] = None,
        tesseract_path: Optional[str] = None,
        language: str = "eng+chi_sim"
    ):
        self.multimodal_client = multimodal_client
        self.language = language
        
        # Set Tesseract path (Windows users may need this)
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # Supported image formats
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp'}
    
    def extract_text_from_image(
        self, 
        image_path: str, 
        use_multimodal: bool = True,
        confidence_threshold: int = 30
    ) -> Dict[str, Any]:
        """Extract text from image"""
        try:
            # Validate file
            if not os.path.exists(image_path):
                raise FileNotFoundError(f"Image file not found: {image_path}")
            
            file_ext = Path(image_path).suffix.lower()
            if file_ext not in self.supported_formats:
                raise ValueError(f"Unsupported image format: {file_ext}")
            
            result = {
                "file_path": image_path,
                "extracted_text": "",
                "confidence": 0.0,
                "method": "",
                "success": False,
                "error": None
            }
            
            # Prioritize multimodal model
            if use_multimodal and self.multimodal_client:
                try:
                    logger.info(f"🔍 Using multimodal model to extract text: {image_path}")
                    extracted_text = self.multimodal_client.extract_text_from_image(image_path)
                    result.update({
                        "extracted_text": extracted_text,
                        "confidence": 0.9,  # Multimodal models are usually more accurate
                        "method": "multimodal",
                        "success": True
                    })
                    logger.info(f"✅ Multimodal OCR successful: {len(extracted_text)} characters")
                    return result
                except Exception as e:
                    logger.warning(f"⚠️ Multimodal OCR failed, falling back to Tesseract: {str(e)}")
            
            # Fallback to Tesseract OCR
            logger.info(f"🔍 Using Tesseract to extract text: {image_path}")
            image = Image.open(image_path)
            
            # Get detailed OCR data
            ocr_data = pytesseract.image_to_data(
                image, 
                lang=self.language, 
                output_type=pytesseract.Output.DICT
            )
            
            # Extract text and confidence
            texts = []
            confidences = []
            
            for i, conf in enumerate(ocr_data['conf']):
                if int(conf) > confidence_threshold:
                    text = ocr_data['text'][i].strip()
                    if text:
                        texts.append(text)
                        confidences.append(int(conf))
            
            extracted_text = ' '.join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            result.update({
                "extracted_text": extracted_text,
                "confidence": avg_confidence / 100.0,  # Convert to 0-1 range
                "method": "tesseract",
                "success": len(extracted_text) > 0
            })
            
            logger.info(f"✅ Tesseract OCR completed: {len(extracted_text)} characters, confidence: {avg_confidence:.1f}%")
            return result
            
        except Exception as e:
            logger.error(f"❌ OCR processing failed {image_path}: {str(e)}")
            return {
                "file_path": image_path,
                "extracted_text": "",
                "confidence": 0.0,
                "method": "failed",
                "success": False,
                "error": str(e)
            }
    
    def batch_extract_text(
        self, 
        image_paths: List[str],
        use_multimodal: bool = True,
        confidence_threshold: int = 30
    ) -> List[Dict[str, Any]]:
        """Batch extract text from images"""
        results = []
        
        logger.info(f"📚 Starting batch OCR processing: {len(image_paths)} files")
        
        for i, image_path in enumerate(image_paths, 1):
            logger.info(f"🔄 Processing {i}/{len(image_paths)}: {os.path.basename(image_path)}")
            
            result = self.extract_text_from_image(
                image_path, 
                use_multimodal=use_multimodal,
                confidence_threshold=confidence_threshold
            )
            results.append(result)
        
        # Count results
        successful = sum(1 for r in results if r["success"])
        logger.info(f"✅ Batch OCR completed: {successful}/{len(image_paths)} successful")
        
        return results
    
    def extract_text_from_directory(
        self, 
        directory_path: str,
        recursive: bool = True,
        use_multimodal: bool = True,
        confidence_threshold: int = 30
    ) -> List[Dict[str, Any]]:
        """Extract text from all images in directory"""
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        # Find all image files
        image_files = []
        pattern = "**/*" if recursive else "*"
        
        for ext in self.supported_formats:
            image_files.extend(directory.glob(f"{pattern}{ext}"))
            image_files.extend(directory.glob(f"{pattern}{ext.upper()}"))
        
        image_paths = [str(f) for f in image_files]
        
        logger.info(f"📁 Found {len(image_paths)} image files in directory {directory_path}")
        
        return self.batch_extract_text(
            image_paths, 
            use_multimodal=use_multimodal,
            confidence_threshold=confidence_threshold
        )
    
    def get_image_info(self, image_path: str) -> Dict[str, Any]:
        """Get basic image information"""
        try:
            with Image.open(image_path) as img:
                return {
                    "file_path": image_path,
                    "format": img.format,
                    "mode": img.mode,
                    "size": img.size,
                    "width": img.width,
                    "height": img.height,
                    "has_transparency": img.mode in ('RGBA', 'LA', 'P')
                }
        except Exception as e:
            logger.error(f"Failed to get image info for {image_path}: {str(e)}")
            return {"file_path": image_path, "error": str(e)}
    
    def preprocess_image(self, image_path: str, output_path: str = None) -> str:
        """Preprocess image to improve OCR effectiveness"""
        try:
            with Image.open(image_path) as img:
                # Convert to RGB mode
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # Resize if image is too large
                max_size = 2000
                if max(img.size) > max_size:
                    ratio = max_size / max(img.size)
                    new_size = (int(img.width * ratio), int(img.height * ratio))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)
                
                # Save processed image
                if output_path is None:
                    output_path = str(Path(image_path).with_suffix('.processed.jpg'))
                
                img.save(output_path, 'JPEG', quality=95)
                logger.info(f"✅ Image preprocessing completed: {output_path}")
                return output_path
                
        except Exception as e:
            logger.error(f"Image preprocessing failed {image_path}: {str(e)}")
            return image_path