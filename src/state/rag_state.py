""" Rag state definition for LangGraph"""

from typing import List
from pydantic import BaseModel
from langchain_core.documents import Document

class RAGState(BaseModel):
    """ state for the RAG system"""
    question: str
    retriver_docs: List[Document]
    answer: str = ""
