"""
RAGエンジンモジュール
"""
from typing import List, Dict, Any, Optional
import logging
import hashlib
import json
import os
import time
from functools import lru_cache
import concurrent.futures

from src.rag.llm_factory import LLMFactory
from src.vector_store.tenant_isolation import TenantVectorStore
from src.core.document_manager import DocumentManager

class RAGEngine:
    """
    RAGのコアロジックを処理するエンジン
    """

    def __init__(self, tenant_id: str, enable_caching: bool = True, max_workers: int = 3):
        """
        Args:
            tenant_id: テナントID
            enable_caching: キャッシュ機能の有効化
            max_workers: 並列処理の最大ワーカー数
        """
        self.logger = logging.getLogger(__name__)
        self.tenant_id = tenant_id
        self.enable_caching = enable_caching
        self.max_workers = max_workers
        
        # DocumentManagerはチャンク内容の取得に利用
        self.doc_manager = DocumentManager(tenant_id)
        self.vector_store = self.doc_manager.vector_store
        self.llm_factory = LLMFactory()
        
        # キャッシュディレクトリの作成
        if enable_caching:
            self.cache_dir = f"./rag_cache_{tenant_id}"
            os.makedirs(self.cache_dir, exist_ok=True)

    def query(self, user_query: str, llm_model_name: str = "gpt-4.1-mini") -> Dict[str, Any]:
        """
        ユーザーの質問に対してRAGを実行する（最適化版）
        """
        start_time = time.time()
        self.logger.info(f"Executing RAG query for tenant {self.tenant_id}: '{user_query[:50]}...'")

        # キャッシュチェック
        if self.enable_caching:
            cache_key = self._generate_cache_key(user_query, llm_model_name)
            cached_result = self._get_cached_result(cache_key)
            if cached_result:
                self.logger.info(f"Using cached RAG result for query: {user_query[:30]}...")
                cached_result['metadata']['cached'] = True
                cached_result['metadata']['response_time'] = time.time() - start_time
                return cached_result

        # 1. ベクトル検索で関連チャンクのIDを取得（並列処理対応）
        search_results = self._parallel_vector_search(user_query)
        retrieved_chunk_ids = [result["id"] for result in search_results]
        self.logger.info(f"Retrieved {len(retrieved_chunk_ids)} chunks from vector store.")

        if not retrieved_chunk_ids:
            result = {"answer": "関連する情報が見つかりませんでした。", "context": [], "metadata": {}}
            result['metadata']['response_time'] = time.time() - start_time
            return result

        # 2. IDからチャンクの内容を取得（並列処理）
        retrieved_chunks = self._parallel_chunk_retrieval(retrieved_chunk_ids)
        context_str = self._construct_context(retrieved_chunks)

        # 3. LLMへのプロンプトを作成
        prompt_messages = self._construct_prompt_messages(user_query, context_str)

        # 4. LLMに問い合わせ
        llm = self.llm_factory.get_model(llm_model_name)
        if not llm:
            result = {"answer": "LLMの初期化に失敗しました。", "context": [], "metadata": {}}
            result['metadata']['response_time'] = time.time() - start_time
            return result

        answer = llm.invoke(prompt_messages, model=llm_model_name)
        self.logger.info("Received response from LLM.")

        result = {
            "answer": answer,
            "context": retrieved_chunks,
            "metadata": {
                "retrieved_chunk_ids": retrieved_chunk_ids,
                "llm_model_used": llm_model_name,
                "response_time": time.time() - start_time,
                "cached": False
            }
        }

        # キャッシュに保存
        if self.enable_caching:
            self._cache_result(cache_key, result)

        return result

    def _parallel_vector_search(self, query: str) -> List[Dict[str, Any]]:
        """並列処理によるベクトル検索"""
        try:
            # 複数の検索戦略を並列実行
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {
                    executor.submit(self.vector_store.search, query, 5): "default",
                    executor.submit(self.vector_store.search, query, 3): "focused",
                    executor.submit(self.vector_store.search, query, 7): "broad"
                }
                
                results = []
                for future in concurrent.futures.as_completed(futures, timeout=10):
                    try:
                        search_result = future.result()
                        results.extend(search_result)
                    except Exception as e:
                        self.logger.warning(f"Vector search failed: {e}")
                
                # 重複除去とスコアによるソート
                unique_results = self._deduplicate_results(results)
                return unique_results[:5]  # 上位5件を返す
                
        except Exception as e:
            self.logger.error(f"Parallel vector search failed: {e}")
            return self.vector_store.search(query, num_neighbors=5)

    def _parallel_chunk_retrieval(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """並列処理によるチャンク取得"""
        if not chunk_ids:
            return []
        
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                # チャンクIDをバッチに分割
                batch_size = max(1, len(chunk_ids) // self.max_workers)
                batches = [chunk_ids[i:i + batch_size] for i in range(0, len(chunk_ids), batch_size)]
                
                futures = [executor.submit(self.doc_manager.get_chunks_by_ids, batch) for batch in batches]
                
                all_chunks = []
                for future in concurrent.futures.as_completed(futures, timeout=15):
                    try:
                        chunks = future.result()
                        all_chunks.extend(chunks)
                    except Exception as e:
                        self.logger.warning(f"Chunk retrieval failed: {e}")
                
                return all_chunks
                
        except Exception as e:
            self.logger.error(f"Parallel chunk retrieval failed: {e}")
            return self.doc_manager.get_chunks_by_ids(chunk_ids)

    def _deduplicate_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """検索結果の重複除去"""
        seen_ids = set()
        unique_results = []
        
        for result in results:
            if result.get("id") not in seen_ids:
                seen_ids.add(result.get("id"))
                unique_results.append(result)
        
        # スコアでソート
        return sorted(unique_results, key=lambda x: x.get("score", 0), reverse=True)

    def _generate_cache_key(self, query: str, model_name: str) -> str:
        """キャッシュキーの生成"""
        key_data = f"{self.tenant_id}_{query}_{model_name}"
        return hashlib.sha256(key_data.encode()).hexdigest()

    def _get_cached_result(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """キャッシュから結果を取得"""
        if not self.enable_caching:
            return None
        
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")
        if os.path.exists(cache_file):
            try:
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
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        except Exception as e:
            self.logger.warning(f"Failed to save cache: {e}")

    def _construct_context(self, chunks: List[Dict[str, Any]]) -> str:
        """検索結果のチャンクからLLMに渡すコンテキスト文字列を構築する（最適化版）"""
        if not chunks:
            return ""
        
        context_lines = []
        for i, chunk in enumerate(chunks[:5]):  # 最大5チャンクまで
            file_name = chunk["metadata"].get("file_name", "不明なファイル")
            chunk_num = chunk["metadata"].get("chunk_number", "?")
            confidence = chunk["metadata"].get("confidence", 0)
            
            context_lines.append(f"--- ファイル名: {file_name} (チャンク {chunk_num}, 信頼度: {confidence:.2f}) ---")
            context_lines.append(chunk["text"][:1000])  # 最大1000文字まで
        
        return "\n\n".join(context_lines)

    def _construct_prompt_messages(self, query: str, context: str) -> List[Dict[str, str]]:
        """LLMに渡す最終的なプロンプトメッセージリストを構築する（最適化版）"""
        system_prompt = f"""
        あなたは優秀なAIアシスタントです。
        以下の参考情報に基づいて、ユーザーの質問に日本語で回答してください。
        
        回答のガイドライン:
        1. 参考情報に含まれる事実のみに基づいて回答する
        2. 推測や一般的な知識で補完しない
        3. 参考情報に答えがない場合は、その旨を明確に伝える
        4. 回答は簡潔で分かりやすくする
        5. 必要に応じて参考情報の出典を明記する
        """
        
        user_prompt = f"""
        --- 参考情報 ---
        {context}
        
        --- 質問 ---
        {query}
        """

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]