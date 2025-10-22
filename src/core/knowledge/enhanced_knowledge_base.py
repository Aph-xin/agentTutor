import json
import os
from typing import List, Optional, Dict, Any
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from src.interfaces.knowledge import IKnowledgeBase
from src.utils.config.config import VectorStoreConfig
import logging

logger = logging.getLogger(__name__)

class EnhancedKnowledgeBase(IKnowledgeBase):
    """增强版知识库，支持向量搜索和多模态内容"""
    
    def __init__(
        self,
        txt_file: str,
        vector_store_config: Optional[VectorStoreConfig] = None,
        persist_directory: str = "./data/chroma_db",
        collection_name: str = "knowledge_base"
    ):
        self.txt_file = txt_file
        self.config = vector_store_config or VectorStoreConfig()
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # 文档存储
        self.docs = []
        self.doc_splits = []
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        
        # 向量存储
        self.embedding_model = OpenAIEmbeddings()
        self.vectorstore = None
        self.retriever = None
        
        # 初始化向量存储
        self._init_vectorstore()
    
    def _init_vectorstore(self):
        """初始化向量存储"""
        try:
            os.makedirs(self.persist_directory, exist_ok=True)
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                collection_name=self.collection_name,
                embedding_function=self.embedding_model
            )
            self.retriever = self.vectorstore.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )
            logger.info(f"✅ 向量存储初始化成功: {self.persist_directory}")
        except Exception as e:
            logger.error(f"❌ 向量存储初始化失败: {str(e)}")
            self.vectorstore = None
            self.retriever = None
    
    def load_documents(self) -> None:
        """加载文档到知识库"""
        try:
            # 加载原始文档
            loader = TextLoader(self.txt_file)
            self.docs = loader.load()
            self.doc_splits = self.text_splitter.split_documents(self.docs)
            
            # 添加到向量存储
            if self.vectorstore and self.doc_splits:
                self.vectorstore.add_documents(self.doc_splits)
                logger.info(f"✅ 已加载 {len(self.docs)} 个文档到知识库")
            
        except Exception as e:
            logger.error(f"❌ 文档加载失败: {str(e)}")
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """相似性搜索"""
        if not self.retriever:
            logger.warning("⚠️ 向量存储未初始化，无法进行相似性搜索")
            return []
        
        try:
            results = self.retriever.invoke(query, k=k)
            logger.info(f"🔍 相似性搜索完成: 查询='{query[:50]}...', 结果数={len(results)}")
            return results
        except Exception as e:
            logger.error(f"❌ 相似性搜索失败: {str(e)}")
            return []
    
    def retrieve_documents(self, query: str, top_k: int = 3) -> List[Document]:
        """检索相关文档（别名方法）"""
        return self.similarity_search(query, k=top_k)
    
    def add_document(self, content: str, metadata: Optional[Dict] = None) -> None:
        """添加新文档到知识库"""
        try:
            # 创建文档
            doc = Document(page_content=content, metadata=metadata or {})
            self.docs.append(doc)
            
            # 分割文档
            splits = self.text_splitter.split_documents([doc])
            self.doc_splits.extend(splits)
            
            # 添加到向量存储
            if self.vectorstore and splits:
                self.vectorstore.add_documents(splits)
                logger.info(f"✅ 已添加文档到知识库: {len(splits)} 个片段")
            
        except Exception as e:
            logger.error(f"❌ 添加文档失败: {str(e)}")
    
    def add_multimodal_content(
        self, 
        content: str, 
        source_file: str, 
        content_type: str = "multimodal",
        topic: str = ""
    ) -> None:
        """添加多模态内容到知识库"""
        metadata = {
            "source": source_file,
            "type": content_type,
            "topic": topic,
            "is_multimodal": True
        }
        self.add_document(content, metadata)
        logger.info(f"✅ 已添加多模态内容: {source_file} ({content_type})")
    
    def search_by_topic(self, topic: str, k: int = 4) -> List[Document]:
        """按主题搜索文档"""
        if not self.retriever:
            return []
        
        try:
            # 构建主题搜索查询
            query = f"主题: {topic}"
            results = self.retriever.invoke(query, k=k)
            logger.info(f"🔍 主题搜索完成: 主题='{topic}', 结果数={len(results)}")
            return results
        except Exception as e:
            logger.error(f"❌ 主题搜索失败: {str(e)}")
            return []
    
    def search_multimodal_content(self, query: str, k: int = 4) -> List[Document]:
        """搜索多模态内容"""
        if not self.retriever:
            return []
        
        try:
            # 搜索多模态内容
            results = self.retriever.invoke(query, k=k)
            # 过滤多模态内容
            multimodal_results = [
                doc for doc in results 
                if doc.metadata.get("is_multimodal", False)
            ]
            logger.info(f"🔍 多模态内容搜索完成: 查询='{query[:50]}...', 结果数={len(multimodal_results)}")
            return multimodal_results
        except Exception as e:
            logger.error(f"❌ 多模态内容搜索失败: {str(e)}")
            return []
    
    def get_all_split(self) -> List[Document]:
        """获取所有分割文档"""
        return self.doc_splits
    
    def get_documents(self) -> List[Document]:
        """获取所有原始文档"""
        return self.docs
    
    def get_multimodal_documents(self) -> List[Document]:
        """获取所有多模态文档"""
        return [
            doc for doc in self.docs 
            if doc.metadata.get("is_multimodal", False)
        ]
    
    def save_documents(self, filepath: str) -> None:
        """保存文档到文件"""
        data = {
            "original_documents": [doc.page_content for doc in self.docs],
            "split_documents": [split.page_content for split in self.doc_splits],
            "metadata": [doc.metadata for doc in self.docs]
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    
    def load_from_file(self, filepath: str) -> None:
        """从文件加载文档"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 重建文档
        self.docs = []
        for i, content in enumerate(data.get("original_documents", [])):
            metadata = data.get("metadata", [{}])[i] if i < len(data.get("metadata", [])) else {}
            self.docs.append(Document(page_content=content, metadata=metadata))
        
        # 重建分割文档
        self.doc_splits = [Document(page_content=content) for content in data.get("split_documents", [])]
        
        # 重新添加到向量存储
        if self.vectorstore and self.doc_splits:
            self.vectorstore.add_documents(self.doc_splits)
    
    def load_archived_documents(self, archive_dir: str) -> None:
        """加载归档文档并重建向量存储"""
        try:
            docs_filepath = os.path.join(archive_dir, "knowledge_documents.json")
            if not os.path.exists(docs_filepath):
                logger.warning(f"归档文档文件不存在: {docs_filepath}")
                return
            
            # 清理当前内存与向量存储
            self.docs = []
            self.doc_splits = []
            if self.vectorstore:
                try:
                    # 重建集合以避免重复
                    self.vectorstore.delete_collection()
                except Exception:
                    pass
                self._init_vectorstore()
            
            # 加载归档文件并恢复到向量库
            self.load_from_file(docs_filepath)
            logger.info(f"✅ 已从归档加载知识库: {docs_filepath}")
        except Exception as e:
            logger.error(f"❌ 加载归档文档失败: {str(e)}")
    
    def remove_document(self, index: int) -> None:
        """移除文档"""
        if 0 <= index < len(self.docs):
            self.docs.pop(index)
            # 重新分割所有文档
            self.doc_splits = self.text_splitter.split_documents(self.docs)
            # 重新构建向量存储
            if self.vectorstore:
                self.vectorstore.delete_collection()
                self._init_vectorstore()
                if self.doc_splits:
                    self.vectorstore.add_documents(self.doc_splits)
    
    def update_document(self, index: int, content: str) -> None:
        """更新文档"""
        if 0 <= index < len(self.docs):
            self.docs[index].page_content = content
            # 重新分割所有文档
            self.doc_splits = self.text_splitter.split_documents(self.docs)
            # 重新构建向量存储
            if self.vectorstore:
                self.vectorstore.delete_collection()
                self._init_vectorstore()
                if self.doc_splits:
                    self.vectorstore.add_documents(self.doc_splits)
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取知识库统计信息"""
        total_docs = len(self.docs)
        total_splits = len(self.doc_splits)
        multimodal_docs = len(self.get_multimodal_documents())
        
        return {
            "total_documents": total_docs,
            "total_splits": total_splits,
            "multimodal_documents": multimodal_docs,
            "text_documents": total_docs - multimodal_docs,
            "vectorstore_initialized": self.vectorstore is not None
        }
