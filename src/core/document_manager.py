"""
ドキュメント管理モジュール

アップロードされたドキュメントの処理、状態管理、永続化を行う。
"""
import streamlit as st
import os
import uuid
from datetime import datetime
import logging
from typing import List, Dict, Any, Optional
import pandas as pd
from google.cloud import firestore
from google.api_core import exceptions

from src.core.document_processor import DocumentProcessor
from src.core.chunk_processor import ChunkProcessor
from src.vector_store.tenant_isolation import TenantVectorStore

class DocumentManager:
    """
    ドキュメントのライフサイクルを管理するクラス
    """

    def __init__(self, tenant_id: str):
        self.logger = logging.getLogger(__name__)
        self.tenant_id = tenant_id
        
        # GCP設定
        self.gcp_project_id = os.getenv("GCP_PROJECT_ID")
        self.gcp_location = os.getenv("GCP_REGION", "asia-northeast1")
        self.gcs_bucket_name = os.getenv("GCS_BUCKET_NAME_FOR_VECTOR_SEARCH")

        if not all([self.gcp_project_id, self.gcs_bucket_name]):
            st.error("GCP設定の環境変数が不足しています。")
            st.stop()

        self.processor = DocumentProcessor()
        self.chunker = ChunkProcessor()
        self.vector_store = TenantVectorStore(tenant_id, self.gcp_project_id, self.gcp_location, self.gcs_bucket_name)
        
        self.temp_dir = f"./temp_{self.tenant_id}"
        os.makedirs(self.temp_dir, exist_ok=True)

        # Firestoreクライアント
        self.db = firestore.Client()
        self.doc_collection_path = f"tenants/{self.tenant_id}/documents"
        self.chunk_collection_path = f"tenants/{self.tenant_id}/chunks"

    def get_all_documents(self, search: str = "", status_filter: str = "すべて") -> List[Dict[str, Any]]:
        try:
            query = self.db.collection(self.doc_collection_path).order_by("uploaded_at", direction=firestore.Query.DESCENDING)
            docs = [doc.to_dict() for doc in query.stream()]
            # TODO: サーバーサイドでのフィルタリングを実装
            if search:
                docs = [d for d in docs if search.lower() in d.get("name", "").lower()]
            if status_filter != "すべて":
                docs = [d for d in docs if d.get("status") == status_filter]
            return docs
        except Exception as e:
            self.logger.error(f"Failed to get documents from Firestore: {e}")
            return []

    def upload_and_process_documents(self, uploaded_files: List[st.runtime.uploaded_file_manager.UploadedFile]):
        # ... (処理はほぼ同じだが、保存先をFirestoreに変更)
        pass

    def _update_doc_status(self, doc_id: str, status: str, details: Dict = None):
        """Firestoreのドキュメントステータスを更新"""
        update_data = {"status": status, "updated_at": datetime.utcnow()}
        if details:
            update_data.update(details)
        self.db.collection(self.doc_collection_path).document(doc_id).update(update_data)

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        """FirestoreからチャンクIDでチャンク情報を取得"""
        chunks = []
        for chunk_id in chunk_ids:
            try:
                doc = self.db.collection(self.chunk_collection_path).document(chunk_id).get()
                if doc.exists:
                    chunks.append(doc.to_dict())
            except Exception as e:
                self.logger.error(f"Failed to get chunk {chunk_id}: {e}")
        return chunks

    # ... (他のメソッドもFirestoreを使うように修正)
