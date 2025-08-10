from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseParser(ABC):
    """
    全てのパーサーの基底クラス
    """
    @abstractmethod
    def parse(self, file_path: str) -> Dict[str, Any]:
        """
        ファイルをパースし、テキストとメタデータを抽出する
        
        Args:
            file_path: パース対象のファイルパス
        
        Returns:
            {
                "text": str,
                "metadata": Dict[str, Any]
            }
        """
        pass