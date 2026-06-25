from src import state
from src.state.rag_state import RagState

class RAGNodes:
    """ Contains node functions for the RAG workflow"""
    def __init__(self, retriver, llm):
        """ Initialize the RAG nodes
        Args:
            retriver: retriver to use for the nodes
            llm: llm to use for the nodes
        """
        self.retriver = retriver
        self.llm = llm

    def retrive_docs(self, state: RagState)-> RagState:
        """  Retrive relevant documents node
        Args:
             State: Ragstate 
        Returns:
             Updated RagState with retrived documents
        """
        docs = self.retriver.invoke(state.question)
        return RagState(
            question=state.question,
            retriver_docs=docs,
            answer=""
        )
    def generate_answer(self, State: RagState)-> RagState:
        """ Generate Answer from retrived documents node
        Args:
             state: Current RagState with retrived documents
             Returns: updated RagState with generated answer"""
        # combine retrived documents into context
        context ="\n".join([doc.page_content for doc in state.retrived_docs])
        # prompt
        prompt = f"""Answer the question based on the context provided.
        \nQuestion: {state.question}\nContext: {context}"""

        # generate Response
        resonse = self.llm.invoke(prompt)
        return RagState(
            question=state.question,
            retriver_docs=state.retriver_docs,
            answer=resonse.content
        )
