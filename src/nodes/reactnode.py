import uuid
from typing import List, Optional
from langgraph.prebuilt import create_react_agent
from src.state.rag_state import RAGState

from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage

 #wikipedia search tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun

class RAGNodes:
    """ Contains node functions for RAG workflow"""
    def __init__(self, retriver, llm):
        """ Initialize the RAG nodes
        Args:
            retriver: retriver to use for the nodes
            llm: llm to use for the nodes
        """
        self.retriver = retriver
        self.llm = llm
        self._agent = None
    
    def retrive_docs(self, state: RAGState)-> RAGState:
        """  Retrive relevant documents node
        Args:
             State: Ragstate 
        Returns:
             Updated RagState with retrived documents
        """
        docs = self.retriver.invoke(state.question)
        return RAGState(
            question = state.question,
            retriver_docs = docs
        )
    

    #build tools
    def _build_tools(self)-> List[Tool]:
        """ Build retrivertool and wikki for the React agent"""
        def retriver_tool_fn(query:str)-> str:
            docs = self.retriver.invoke(query)
            if not docs:
                return "NO relevant documents found."
            merged = []
            for i,d in enumerate(docs[:8], start=1):
                meta = d.metadata if hasattr(d, "metadata") else {}
                title = meta.get("title") or meta.get("source") or f"doc_{i}" 
                merged.append(f"[{i}] {title}\n{d.page_content}")
            return "\n\n".join(merged)
        
        retriever_tool=Tool(
            name="retriver",
            description="fetch passages from indexed vector store relevant to the question",
            func = retriver_tool_fn
        )
        wiki = WikipediaQueryRun(
            api_wrapper= WikipediaAPIWrapper(top_k_results = 3, lang="en")
        )
        wikipedia_tool = Tool(
            name="wikipedia",
            description ="search wikipedia for general knowledge.",
            func = wiki.run 
        )
        return [retriever_tool, wikipedia_tool]
        

    #build agent
    def _build_agent(self):
        """ React agent with tools"""
        tools = self._build_tools()
        system_prompt = (
            "You are a helpful RAG assistant."
            "Prefer 'retiver' for user-provided docs; use 'wikipedia' for general knowledge."
            "Return only final useful answer."

        )
        #self._agent = create_react_agent(self.llm, tools=tools,prompt=system_prompt)
        self._agent = create_react_agent( self.llm,tools=tools)

    
    def generate_answer( self, state:RAGState)-> RAGState:
        """ Generate Answer from retrived documents node
        Args:
             state: Current RagState with retrived documents
             Returns: updated RagState with generated answer"""
        if self._agent is None:
            self._build_agent()
        
        #result = self._agent.invoke({"message": [HumanMessage(content = state.question)]})
        result = self._agent.invoke({"messages": [ HumanMessage(content=state.question)]})
        
            #message = result.get("message",[])
        messages = result.get("messages", [])

        answer: Optional[str] = None
        if messages:
            answer_msg = messages[-1]
            answer = getattr(answer_msg, "content", None)      
        return RAGState(
            question=state.question,
            retriver_docs=state.retriver_docs,
            answer=answer or "Could not generate an answer."
        )