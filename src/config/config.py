import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

# Load environment variables
load_dotenv()

class Config:
    """ Configuration class for RAG system"""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

    # LLM Configuration
    LLM_MODEL = "gpt-4o-mini"

    #Document processing
    CHUNK_SIZE = 500
    CHUNK_OVERLAP = 50

    @classmethod
    def get_llm(cls):
        """Initialize and return the configured language model."""
        if not cls.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is not set. Please add it to your .env file.")
        return init_chat_model(model=cls.LLM_MODEL, openai_api_key=cls.OPENAI_API_KEY)

    # Default urls
    DEFAULT_URLS = [
        "https://lilianweng.github.io/posts/2023-06-23-agent/",
        "https://lilianweng.github.io/posts/2024-04-12-diffusion-video/"
    ]
    