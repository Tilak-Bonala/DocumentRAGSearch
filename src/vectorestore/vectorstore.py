from typing import List
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_core.documents import Document

class VectorStore:
    """ Vector store for storing  documents and their embeddings"""
    def __init__ (self):
        """ initialize the vector store with FAISS and OpenAI embeddings."""
        self.embeddings = OpenAIEmbeddings()
        self.vector_store = None
        self.retriever = None

    def create_retriever(self, documents: List[Document]):
        """ Create retriever from documents. 
        Args:
        
        documents: List of documents to embed and store in the vector store. """
        self.vector_store = FAISS.from_documents(documents,self.embeddings)
        self.retriever = self.vector_store.as_retriever()

    def get_retriever(self):
        """ Get the retriever for querying the vector store. """
        if self.retriever is None:
            raise ValueError("Retriever not created. Call create_retriver first.")
        return self.retriever
    
    def retrive(self, query: str, k: int=4) ->List[Document]:
        """ Retrive relevant document from the vectore store for query
        Args:
        Query: The query to search for relevant documents.
        K: The number of relevant documents to retrive."""
        if self.retriver in None:
            raise ValueError("Retriver not initialized. Call create_retriver first. ")
        return self.retriever.invoke(query)
