import json
import os
from typing import List, Optional
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from src.interfaces.knowledge import IKnowledgeBase
from src.utils.config.config import VectorStoreConfig

class KnowledgeBase(IKnowledgeBase):
    """Implementation of knowledge base management."""
    
    def __init__(
        self,
        txt_file: str,
        vector_store_config: Optional[VectorStoreConfig] = None
    ):
        self.txt_file = txt_file
        self.config = vector_store_config or VectorStoreConfig()
        self.docs = []
        self.doc_splits = []
        self.text_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
    
    def load_documents(self) -> None:
        """Load documents from the knowledge base."""
        loader = TextLoader(self.txt_file)
        self.docs = loader.load()
        self.doc_splits = self.text_splitter.split_documents(self.docs)
    
    def get_all_split(self) -> List[Document]:
        """Get all split documents."""
        return self.doc_splits
    
    def get_documents(self) -> List[Document]:
        """Get all original documents."""
        return self.docs
    
    def save_documents(self, filepath: str) -> None:
        """Save documents to a file."""
        data = {
            "original_documents": [doc.page_content for doc in self.docs],
            "split_documents": [split.page_content for split in self.doc_splits]
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=4)
    
    def load_from_file(self, filepath: str) -> None:
        """Load documents from a file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.docs = [Document(page_content=content) for content in data.get("original_documents", [])]
        self.doc_splits = [Document(page_content=content) for content in data.get("split_documents", [])]
    
    def load_archived_documents(self, archive_dir: str) -> None:
        """Load archived documents."""
        docs_filepath = os.path.join(archive_dir, "knowledge_documents.json")
        self.load_from_file(docs_filepath)
    
    def add_document(self, content: str) -> None:
        """Add a new document to the knowledge base."""
        doc = Document(page_content=content)
        self.docs.append(doc)
        splits = self.text_splitter.split_documents([doc])
        self.doc_splits.extend(splits)
    
    def remove_document(self, index: int) -> None:
        """Remove a document from the knowledge base."""
        if 0 <= index < len(self.docs):
            self.docs.pop(index)
            # Re-split all documents
            self.doc_splits = self.text_splitter.split_documents(self.docs)
    
    def update_document(self, index: int, content: str) -> None:
        """Update a document in the knowledge base."""
        if 0 <= index < len(self.docs):
            self.docs[index].page_content = content
            # Re-split all documents
            self.doc_splits = self.text_splitter.split_documents(self.docs) 