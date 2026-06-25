""" streamlit app for RAG system"""

import streamlit as st
from pathlib import Path
import sys
import time

# add src to path
sys.path.append(str(Path(__file__).parent))


from src.config.config import Config
from src.document_ingestion.document_processor import DocumentProcessor
from src.vectorestore.vectorstore import VectorStore
from src.graph_builder.graph_builder import GraphBuilder

# Page Configuration
st.set_page_config(
    page_title=" Rag Search",
    page_icon=":mag:",
    layout="centered"
)

# simple CSS
st.markdown(
    """
<style>
.stButton > button {
width: 100%;
background-color: #4CAF50;
color: white;
font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

def init_session_state():
    """ Initialize session state variables"""
    if 'rag_system' not in st.session_state:
        st.session_state.rag_system = None
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
    if 'history' not in st.session_state:
        st.session_state.history = []

@st.cache_resource
def initialize_rag():
    """ Initialize the RAG system (Cached)"""
    try:
        # Initialized components
        config = Config()
        llm = config.get_llm()
        
        # Vector store setup
        vector_store = VectorStore()

        # use default urls

        urls = Config.DEFAULT_URLS

        # Document processing
        doc_processor = DocumentProcessor()

        documents = doc_processor.process_url(urls)

        #Vector store creation
        vector_store.create_retriever(documents)

        # Graph builder setup
        graph_builder = GraphBuilder(
            retriver=vector_store.get_retriever(),
            llm=llm
        )
        graph_builder.build()
        return graph_builder,len(documents)
    except Exception as e:
        st.error(f"Failed to initialize RAG system: {str(e)}")
        return None,0
    

def main():
    """ Main Application function"""

    init_session_state()
    #Title 
    st.title("Document RAG Search :mag:")
    st.markdown("ASk question and get answers grounded in the content of the provided documents.")
    
    if not st.session_state.initialized:
        with st.spinner("Loading system..."):
            rag_system, num_chunks = initialize_rag()
            if rag_system:
                st.session_state.rag_system = rag_system
                st.session_state.initialized = True
                st.success(f" System initialized with {num_chunks} document chunks loaded")
            
    st.markdown("---")

    # search interface  
    with st.form("query_form"):
        question =st.text_input(
            "Enter your question:",
            placeholder="What you want to know about the documents?"
        )
        submit = st.form_submit_button("Search")
    if submit and question:
        if st.session_state.rag_system:
            with st.spinner("Searching..."):
                start_time = time.time()
                # Get answer
                result = st.session_state.rag_system.run(question)
                elapsed_time = time.time() - start_time
                # add to history
                st.session_state.history.append({
                    'question': question,
                    'answer': result['answer'],
                    'time': elapsed_time
                    })
                # display answer
                st.markdown("### Answer:")
                st.success(result['answer'])

                    # show retrieved docs in expander
                with st.expander(" Source Documents"):
                        for i, doc in enumerate(result['retriver_docs'], 1):
                            st.text_area(
                                f"Document {i}",
                                doc.page_content[:300] + "...",
                                height=100,
                                disabled=True,
                            )
    if st.session_state.history:
                st.markdown("---")
                st.markdown("### RecentSearch History")
                for item in reversed(st.session_state.history[-4:]): # show las 4
                    with st.container():
                        st.markdown(f"**Q:** {item['question']}")
                        st.markdown(f"**A:** {item['answer'][200]}...")
                        st.caption(f"Time:{item['time']:.2f}s")
                        st.markdown("")

if __name__ == "__main__":
    main()
