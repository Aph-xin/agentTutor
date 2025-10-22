from typing import List, Dict, Optional, Any
import os
import logging
from pathlib import Path
from PIL import Image
import pytesseract
from src.llm.multimodal import MultimodalClient

logger = logging.getLogger(__name__)

class OCRProcessor:
    """OCR处理器，支持多种图片格式的文字提取"""
    
    def __init__(
        self, 
        multimodal_client: Optional[MultimodalClient] = None,
        tesseract_path: Optional[str] = None,
        language: str = "eng+chi_sim"
    ):
        self.multimodal_client = multimodal_client
        self.language = language
        
        # 设置Tesseract路径（Windows用户可能需要）
        if tesseract_path:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # 支持的图片格式
        self.supported_formats = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif', '.webp'}
    
    def extract_text_from_image(
        self, 
        image_path: str, 
        use_multimodal: bool = True,
        confidence_threshold: int = 30
    ) -> Dict[str, Any]:
        """从图片中提取文字"""
        try:
            # 验证文件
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
            
            # 优先使用多模态模型
            if use_multimodal and self.multimodal_client:
                try:
                    logger.info(f"🔍 使用多模态模型提取文字: {image_path}")
                    extracted_text = self.multimodal_client.extract_text_from_image(image_path)
                    result.update({
                        "extracted_text": extracted_text,
                        "confidence": 0.9,  # 多模态模型通常更准确
                        "method": "multimodal",
                        "success": True
                    })
                    logger.info(f"✅ 多模态OCR成功: {len(extracted_text)} 字符")
                    return result
                except Exception as e:
                    logger.warning(f"⚠️ 多模态OCR失败，回退到Tesseract: {str(e)}")
            
            # 回退到Tesseract OCR
            logger.info(f"🔍 使用Tesseract提取文字: {image_path}")
            image = Image.open(image_path)
            
            # 获取详细OCR数据
            ocr_data = pytesseract.image_to_data(
                image, 
                lang=self.language, 
                output_type=pytesseract.Output.DICT
            )
            
            # 提取文字和置信度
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
                "confidence": avg_confidence / 100.0,  # 转换为0-1范围
                "method": "tesseract",
                "success": len(extracted_text) > 0
            })
            
            logger.info(f"✅ Tesseract OCR完成: {len(extracted_text)} 字符, 置信度: {avg_confidence:.1f}%")
            return result
            
        except Exception as e:
            logger.error(f"❌ OCR处理失败 {image_path}: {str(e)}")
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
        """批量提取图片文字"""
        results = []
        
        logger.info(f"📚 开始批量OCR处理: {len(image_paths)} 个文件")
        
        for i, image_path in enumerate(image_paths, 1):
            logger.info(f"🔄 处理 {i}/{len(image_paths)}: {os.path.basename(image_path)}")
            
            result = self.extract_text_from_image(
                image_path, 
                use_multimodal=use_multimodal,
                confidence_threshold=confidence_threshold
            )
            results.append(result)
        
        # 统计结果
        successful = sum(1 for r in results if r["success"])
        logger.info(f"✅ 批量OCR完成: {successful}/{len(image_paths)} 成功")
        
        return results
    
    def extract_text_from_directory(
        self, 
        directory_path: str,
        recursive: bool = True,
        use_multimodal: bool = True,
        confidence_threshold: int = 30
    ) -> List[Dict[str, Any]]:
        """从目录中提取所有图片的文字"""
        directory = Path(directory_path)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")
        
        # 查找所有图片文件
        image_files = []
        pattern = "**/*" if recursive else "*"
        
        for ext in self.supported_formats:
            image_files.extend(directory.glob(f"{pattern}{ext}"))
            image_files.extend(directory.glob(f"{pattern}{ext.upper()}"))
        
        image_paths = [str(f) for f in image_files]
        
        logger.info(f"📁 在目录 {directory_path} 中找到 {len(image_paths)} 个图片文件")
        
        return self.batch_extract_text(
            image_paths, 
            use_multimodal=use_multimodal,
            confidence_threshold=confidence_threshold
        )
    
    def get_image_info(self, image_path: str) -> Dict[str, Any]:
        """获取图片基本信息"""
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
        """预处理图片以提高OCR效果"""
        try:
            with Image.open(image_path) as img:
                # 转换为RGB模式
                if img.mode != 'RGB':
                    img = img.convert('RGB')
                
                # 调整大小（如果图片太大）
                max_size = 2000
                if max(img.size) > max_size:
                    ratio = max_size / max(img.size)
                    new_size = (int(img.width * ratio), int(img.height * ratio))
                    img = img.resize(new_size, Image.Resampling.LANCZOS)
                
                # 保存处理后的图片
                if output_path is None:
                    output_path = str(Path(image_path).with_suffix('.processed.jpg'))
                
                img.save(output_path, 'JPEG', quality=95)
                logger.info(f"✅ 图片预处理完成: {output_path}")
                return output_path
                
        except Exception as e:
            logger.error(f"图片预处理失败 {image_path}: {str(e)}")
            return image_path