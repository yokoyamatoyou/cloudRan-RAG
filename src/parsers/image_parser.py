from .base_parser import BaseParser
from typing import Dict, Any
from src.core.ocr_processor import UnifiedOCRProcessor

class ImageParser(BaseParser):
    """
    画像ファイル（.png, .jpgなど）用のパーサー
    """
    def __init__(self):
        self.ocr_processor = UnifiedOCRProcessor()

    def parse(self, file_path: str) -> Dict[str, Any]:
        """
        画像ファイルをOCR処理し、テキストとメタデータを抽出する
        """
        ocr_result = self.ocr_processor.process_image(file_path)
        
        metadata = {
            "file_type": "image",
            "ocr_method": ocr_result.get("method"),
            "ocr_confidence": ocr_result.get("confidence"),
        }
        
        return {
            "text": ocr_result.get("text", ""),
            "metadata": metadata
        }