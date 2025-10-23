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
    """Enhanced knowledge base supporting vector search and multimodal content"""
    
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
        
        # Document storage
        self.docs = []
        self.doc_splits = []
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        
        # Vector storage
        self.embedding_model = OpenAIEmbeddings()
        self.vectorstore = None
        self.retriever = None
        
        # Initialize vector storage
        self._init_vectorstore()
    
    def _init_vectorstore(self):
        """Initialize vector storage"""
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
            logger.info(f"✅ Vector storage initialized successfully: {self.persist_directory}")
        except Exception as e:
            logger.error(f"❌ Vector storage initialization failed: {str(e)}")
            self.vectorstore = None
            self.retriever = None
    
    def load_documents(self) -> None:
        """Load documents into knowledge base"""
        try:
            # Load original documents
            loader = TextLoader(self.txt_file)
            self.docs = loader.load()
            self.doc_splits = self.text_splitter.split_documents(self.docs)
            
            # Add to vector storage
            if self.vectorstore and self.doc_splits:
                self.vectorstore.add_documents(self.doc_splits)
                logger.info(f"✅ Loaded {len(self.docs)} documents into knowledge base")
            
        except Exception as e:
            logger.error(f"❌ Document loading failed: {str(e)}")
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Similarity search"""
        if not self.retriever:
            logger.warning("⚠️ Vector storage not initialized, cannot perform similarity search")
            return []
        
        try:
            results = self.retriever.invoke(query, k=k)
            logger.info(f"🔍 Similarity search completed: query='{query[:50]}...', results={len(results)}")
            return results
        except Exception as e:
            logger.error(f"❌ Similarity search failed: {str(e)}")
            return []
    
    def retrieve_documents(self, query: str, top_k: int = 3) -> List[Document]:
        """Retrieve relevant documents (alias method)"""
        return self.similarity_search(query, k=top_k)
    
    def add_document(self, content: str, metadata: Optional[Dict] = None) -> None:
        """Add new document to knowledge base"""
        try:
            # Create document
            doc = Document(page_content=content, metadata=metadata or {})
            self.docs.append(doc)
            
            # Split document
            splits = self.text_splitter.split_documents([doc])
            self.doc_splits.extend(splits)
            
            # Add to vector storage
            if self.vectorstore and splits:
                self.vectorstore.add_documents(splits)
                logger.info(f"✅ Document added to knowledge base: {len(splits)} fragments")
            
        except Exception as e:
            logger.error(f"❌ Failed to add document: {str(e)}")
    
    def add_multimodal_content(
        self, 
        content: str, 
        source_file: str, 
        content_type: str = "multimodal",
        topic: str = ""
    ) -> None:
        """Add multimodal content to knowledge base"""
        metadata = {
            "source": source_file,
            "type": content_type,
            "topic": topic,
            "is_multimodal": True
        }
        self.add_document(content, metadata)
        logger.info(f"✅ Multimodal content added: {source_file} ({content_type})")
    
    def search_by_topic(self, topic: str, k: int = 4) -> List[Document]:
        """Search documents by topic"""
        if not self.retriever:
            return []
        
        try:
            # Build topic search query
            query = f"Topic: {topic}"
            results = self.retriever.invoke(query, k=k)
            logger.info(f"🔍 Topic search completed: topic='{topic}', results={len(results)}")
            return results
        except Exception as e:
            logger.error(f"❌ Topic search failed: {str(e)}")
            return []
    
    def search_multimodal_content(self, query: str, k: int = 4) -> List[Document]:
        """Search multimodal content"""
        if not self.retriever:
            return []
        
        try:
            # Search multimodal content
            results = self.retriever.invoke(query, k=k)
            # Filter multimodal content
            multimodal_results = [
                doc for doc in results 
                if doc.metadata.get("is_multimodal", False)
            ]
            logger.info(f"🔍 Multimodal content search completed: query='{query[:50]}...', results={len(multimodal_results)}")
            return multimodal_results
        except Exception as e:
            logger.error(f"❌ Multimodal content search failed: {str(e)}")
            return []
    
    def get_all_split(self) -> List[Document]:
        """Get all split documents"""
        return self.doc_splits
    
    def get_documents(self) -> List[Document]:
        """Get all original documents"""
        return self.docs
    
    def get_multimodal_documents(self) -> List[Document]:
        """Get all multimodal documents"""
        return [
            doc for doc in self.docs 
            if doc.metadata.get("is_multimodal", False)
        ]
    
    def save_documents(self, filepath: str) -> None:
        """Save documents to file"""
        data = {
            "original_documents": [doc.page_content for doc in self.docs],
            "split_documents": [split.page_content for split in self.doc_splits],
            "metadata": [doc.metadata for doc in self.docs]
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    
    def load_from_file(self, filepath: str) -> None:
        """Load documents from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Rebuild documents
        self.docs = []
        for i, content in enumerate(data.get("original_documents", [])):
            metadata = data.get("metadata", [{}])[i] if i < len(data.get("metadata", [])) else {}
            self.docs.append(Document(page_content=content, metadata=metadata))
        
        # Rebuild split documents
        self.doc_splits = [Document(page_content=content) for content in data.get("split_documents", [])]
        
        # Re-add to vector storage
        if self.vectorstore and self.doc_splits:
            self.vectorstore.add_documents(self.doc_splits)
    
    def load_archived_documents(self, archive_dir: str) -> None:
        """Load archived documents and rebuild vector storage"""
        try:
            docs_filepath = os.path.join(archive_dir, "knowledge_documents.json")
            if not os.path.exists(docs_filepath):
                logger.warning(f"Archived document file does not exist: {docs_filepath}")
                return
            
            # Clear current memory and vector storage
            self.docs = []
            self.doc_splits = []
            if self.vectorstore:
                try:
                    # Rebuild collection to avoid duplicates
                    self.vectorstore.delete_collection()
                except Exception:
                    pass
                self._init_vectorstore()
            
            # Load archived file and restore to vector store
            self.load_from_file(docs_filepath)
            logger.info(f"✅ Knowledge base loaded from archive: {docs_filepath}")
        except Exception as e:
            logger.error(f"❌ Failed to load archived documents: {str(e)}")
    
    def remove_document(self, index: int) -> None:
        """Remove document"""
        if 0 <= index < len(self.docs):
            self.docs.pop(index)
            # Re-split all documents
            self.doc_splits = self.text_splitter.split_documents(self.docs)
            # Rebuild vector store
            if self.vectorstore:
                self.vectorstore.delete_collection()
                self._init_vectorstore()
                if self.doc_splits:
                    self.vectorstore.add_documents(self.doc_splits)
    
    def update_document(self, index: int, content: str) -> None:
        """Update document"""
        if 0 <= index < len(self.docs):
            self.docs[index].page_content = content
            # Re-split all documents
            self.doc_splits = self.text_splitter.split_documents(self.docs)
            # Rebuild vector store
            if self.vectorstore:
                self.vectorstore.delete_collection()
                self._init_vectorstore()
                if self.doc_splits:
                    self.vectorstore.add_documents(self.doc_splits)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get knowledge base statistics"""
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
