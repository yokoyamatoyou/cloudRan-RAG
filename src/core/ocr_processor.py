"""
統合OCR処理モジュール
全ての画像系処理を一元化
"""
from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from google.cloud import vision
import easyocr
import pytesseract
from PIL import Image
import logging
import hashlib
import os
from functools import lru_cache
import concurrent.futures
import time

class UnifiedOCRProcessor:
    """
    統合OCRプロセッサー
    - Cloud Vision API
    - EasyOCR
    - Tesseract
    を状況に応じて使い分け
    """
    
    def __init__(self, 
                 prefer_cloud: bool = True,
                 languages: List[str] = ['ja', 'en'],
                 confidence_threshold: float = 0.8,
                 enable_caching: bool = True,
                 max_workers: int = 3):
        """
        Args:
            prefer_cloud: Cloud Vision APIを優先使用
            languages: 対応言語リスト
            confidence_threshold: 信頼度閾値
            enable_caching: キャッシュ機能の有効化
            max_workers: 並列処理の最大ワーカー数
        """
        self.logger = logging.getLogger(__name__)
        self.prefer_cloud = prefer_cloud
        self.languages = languages
        self.confidence_threshold = confidence_threshold
        self.enable_caching = enable_caching
        self.max_workers = max_workers
        
        # キャッシュディレクトリの作成
        if enable_caching:
            self.cache_dir = "./ocr_cache"
            os.makedirs(self.cache_dir, exist_ok=True)
        
        # Cloud Vision クライアント初期化
        if prefer_cloud:
            try:
                self.vision_client = vision.ImageAnnotatorClient()
                self.logger.info("Cloud Vision API initialized")
            except Exception as e:
                self.logger.warning(f"Cloud Vision unavailable: {e}")
                self.vision_client = None
        
        # EasyOCR初期化
        try:
            self.easy_reader = easyocr.Reader(languages)
            self.logger.info("EasyOCR initialized")
        except Exception as e:
            self.logger.warning(f"EasyOCR unavailable: {e}")
            self.easy_reader = None
    
    def process_image(self, 
                     image_path: str,
                     preprocess: bool = True,
                     detect_layout: bool = True) -> Dict[str, Any]:
        """
        画像からテキストを抽出（統合処理）
        
        Returns:
            {
                "text": str,              # 抽出テキスト
                "confidence": float,      # 信頼度スコア
                "layout": Dict,          # レイアウト情報
                "method": str,           # 使用したOCR手法
                "metadata": Dict         # その他メタデータ
            }
        """
        # キャッシュチェック
        if self.enable_caching:
            cache_key = self._generate_cache_key(image_path, preprocess, detect_layout)
            cached_result = self._get_cached_result(cache_key)
            if cached_result:
                self.logger.info(f"Using cached OCR result for {image_path}")
                return cached_result
        
        # 画像読み込み
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # 前処理
        if preprocess:
            image = self._preprocess_image(image)
        
        # レイアウト検出
        layout_info = {}
        if detect_layout:
            layout_info = self._detect_layout(image)
        
        # OCR実行（優先順位に従って）
        result = None
        
        # 並列処理でOCRを実行
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {}
            
            # 1. Cloud Vision API
            if self.prefer_cloud and self.vision_client:
                futures['cloud_vision'] = executor.submit(self._ocr_with_cloud_vision, image_path)
            
            # 2. EasyOCR
            if self.easy_reader:
                futures['easyocr'] = executor.submit(self._ocr_with_easyocr, image)
            
            # 3. Tesseract（フォールバック）
            futures['tesseract'] = executor.submit(self._ocr_with_tesseract, image)
            
            # 結果の取得と評価
            for method, future in futures.items():
                try:
                    ocr_result = future.result(timeout=30)  # 30秒タイムアウト
                    if ocr_result and ocr_result.get('confidence', 0) >= self.confidence_threshold:
                        result = ocr_result
                        result['method'] = method
                        result['layout'] = layout_info
                        break
                except concurrent.futures.TimeoutError:
                    self.logger.warning(f"OCR method {method} timed out")
                except Exception as e:
                    self.logger.error(f"OCR method {method} failed: {e}")
        
        # フォールバック: 最高信頼度の結果を使用
        if not result:
            results = []
            for method, future in futures.items():
                try:
                    ocr_result = future.result(timeout=5)
                    if ocr_result:
                        ocr_result['method'] = method
                        results.append(ocr_result)
                except:
                    continue
            
            if results:
                result = max(results, key=lambda x: x.get('confidence', 0))
                result['layout'] = layout_info
            else:
                result = {
                    "text": "",
                    "confidence": 0.0,
                    "method": "none",
                    "layout": layout_info,
                    "metadata": {"error": "All OCR methods failed"}
                }
        
        # キャッシュに保存
        if self.enable_caching:
            self._cache_result(cache_key, result)
        
        return result
    
    def _generate_cache_key(self, image_path: str, preprocess: bool, detect_layout: bool) -> str:
        """キャッシュキーの生成"""
        file_hash = hashlib.md5()
        with open(image_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b""):
                file_hash.update(chunk)
        
        key_data = f"{file_hash.hexdigest()}_{preprocess}_{detect_layout}_{self.confidence_threshold}"
        return hashlib.sha256(key_data.encode()).hexdigest()
    
    def _get_cached_result(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """キャッシュから結果を取得"""
        if not self.enable_caching:
            return None
        
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(cache_file):
            try:
                import json
                with open(cache_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Failed to load cache: {e}")
        
        return None
    
    def _cache_result(self, cache_key: str, result: Dict[str, Any]) -> None:
        """結果をキャッシュに保存"""
        if not self.enable_caching:
            return
        
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        try:
            import json
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f"Failed to save cache: {e}")
    
    def _preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        画像前処理（最適化版）
        - ノイズ除去
        - コントラスト調整
        - 二値化
        """
        # グレースケール変換
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # ノイズ除去（高速化）
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        
        # コントラスト調整（CLAHE）
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(denoised)
        
        # 適応的二値化
        binary = cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11,
            2
        )
        
        return binary
    
    def _detect_layout(self, image: np.ndarray) -> Dict[str, Any]:
        """
        レイアウト解析
        - テーブル検出
        - カラム検出
        - 画像領域検出
        """
        layout = {
            "tables": [],
            "columns": [],
            "images": [],
            "text_blocks": []
        }
        
        # 輪郭検出によるブロック認識
        contours, _ = cv2.findContours(
            image,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # サイズと縦横比でブロックタイプを推定
            aspect_ratio = w / h if h > 0 else 0
            
            if area > 10000:  # 大きなブロック
                if 0.8 < aspect_ratio < 1.2:  # 正方形に近い
                    layout["images"].append({
                        "bbox": [x, y, w, h],
                        "confidence": 0.7
                    })
                elif aspect_ratio > 3:  # 横長
                    layout["tables"].append({
                        "bbox": [x, y, w, h],
                        "confidence": 0.6
                    })
                else:
                    layout["text_blocks"].append({
                        "bbox": [x, y, w, h],
                        "confidence": 0.8
                    })
        
        return layout
    
    def _ocr_with_cloud_vision(self, image_path: str) -> Optional[Dict[str, Any]]:
        """Cloud Vision API によるOCR"""
        try:
            with open(image_path, 'rb') as image_file:
                content = image_file.read()
            
            image = vision.Image(content=content)
            response = self.vision_client.document_text_detection(
                image=image,
                image_context={"language_hints": self.languages}
            )
            
            if response.error.message:
                self.logger.error(f"Cloud Vision error: {response.error.message}")
                return None
            
            text = response.full_text_annotation.text
            
            # 信頼度スコア計算
            confidence_scores = []
            for page in response.full_text_annotation.pages:
                for block in page.blocks:
                    confidence_scores.append(block.confidence)
            
            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0
            
            return {
                "text": text,
                "confidence": avg_confidence,
                "metadata": {
                    "detected_languages": [
                        lang.language_code 
                        for lang in response.full_text_annotation.pages[0].property.detected_languages
                    ] if response.full_text_annotation.pages else []
                }
            }
            
        except Exception as e:
            self.logger.error(f"Cloud Vision OCR failed: {e}")
            return None
    
    def _ocr_with_easyocr(self, image: np.ndarray) -> Optional[Dict[str, Any]]:
        """EasyOCRによるOCR"""
        try:
            results = self.easy_reader.readtext(image)
            
            if not results:
                return None
            
            texts = []
            confidences = []
            
            for (bbox, text, confidence) in results:
                texts.append(text)
                confidences.append(confidence)
            
            full_text = ' '.join(texts)
            avg_confidence = np.mean(confidences) if confidences else 0
            
            return {
                "text": full_text,
                "confidence": avg_confidence,
                "metadata": {
                    "num_blocks": len(results),
                    "bbox_list": [bbox for bbox, _, _ in results]
                }
            }
            
        except Exception as e:
            self.logger.error(f"EasyOCR failed: {e}")
            return None
    
    def _ocr_with_tesseract(self, image: np.ndarray) -> Dict[str, Any]:
        """Tesseractによるフォールバック処理"""
        try:
            # 言語設定
            lang_str = '+'.join(['jpn' if l == 'ja' else l for l in self.languages])
            
            # OCR実行
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(
                image,
                lang=lang_str,
                config=custom_config
            )
            
            # データ詳細取得
            data = pytesseract.image_to_data(
                image,
                lang=lang_str,
                output_type=pytesseract.Output.DICT
            )
            
            # 信頼度計算
            confidences = [
                int(conf) for conf in data['conf'] 
                if int(conf) > 0
            ]
            avg_confidence = np.mean(confidences) / 100 if confidences else 0
            
            return {
                "text": text.strip(),
                "confidence": avg_confidence,
                "metadata": {
                    "num_words": len([w for w in data['text'] if w.strip()])
                }
            }
            
        except Exception as e:
            self.logger.error(f"Tesseract failed: {e}")
            return {
                "text": "",
                "confidence": 0.0,
                "metadata": {"error": str(e)}
            }