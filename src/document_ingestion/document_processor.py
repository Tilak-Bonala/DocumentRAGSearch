""" Document Processor for ingesting documents into the system and splitting them into chunks. """
from typing import List,Union
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from pathlib import Path
from langchain_community.document_loaders import( WebBaseLoader, PyPDFLoader, TextLoader, PyPDFDirectoryLoader)  

class DocumentProcessor:
    """Handles the document loading and processing for the system."""
    def __init__(self, chunk_size: int=500, chunk_overlap: int= 50):
        """ initialize the document processor with 
         Args:
            chunk size: Size of chunks
              chunk_overlap: overlap between chunks. """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
            )
    def load_from_url(self, url: str)-> List[Document]:
        """ load form url and split into chunks. """  
        loader = WebBaseLoader(url)
        return loader.load()  
        
    def load_from_pdf_dir(self, directory:Union[str, Path])-> List[Document]:
        """ load from pdf directory and split into chunks. """  
        loader = PyPDFDirectoryLoader(str(directory))
        return loader.load()
    
    def load_from_text(self, file_path: Union[str, Path])-> List[Document]:
        """ load from text file and split into chunks. """
        loader = TextLoader(str(file_path), encoding="utf-8")
        return loader.load()
    
    def load_from_pdf(self, file_path: Union[str, Path])-> List[Document]:
        """ load from pdf and split into chunks. """
        loader = PyPDFDirectoryLoader(str("data"))
        return loader.load()
    
    def load_documents(self, source: List[str])-> List[Document]:
        """ load documents based on the source type. """
        docs: List[Document] = []
        for src in source:
            if src.startswith("http://") or src.startswith("https://"):
                docs.extend(self.load_from_url(src))
            elif src.endswith(".pdf"):
                docs.extend(self.load_from_pdf(src))
            elif src.endswith(".txt"):
                docs.extend(self.load_from_text(src))
            elif Path(src).is_dir():
                docs.extend(self.load_from_pdf_dir(src))
            else:
                raise ValueError(f"Unsupported source format: {src}")
        return docs
    def split_documents(self, documents: List[Document])-> List[Document]:
        """ split documents into chunks.
         Args:
          documents: """
        return self.text_splitter.split_documents(documents)
    
    def process_url(self, urls:List[str])-> List[Document]:
        """ process url and split into chunks.
         Args: url: url to process.
          Return:List of processed documents. """
        docs = self.load_from_url(urls)
        return self.split_documents(docs)