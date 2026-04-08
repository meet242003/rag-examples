import os
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
from typing import List, Optional, Any, Dict
from tavily import TavilyClient

# LlamaIndex Imports
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.gemini import GeminiEmbedding
from llama_index.core import Settings

load_dotenv()

class Provider:
    """
    Central provider to initialize Google Gemini, ChromaDB, and Tavily.
    """
    
    def __init__(self):
        # 1. Initialize Google AI
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Error: GOOGLE_API_KEY not found in environment.")
            
        genai.configure(api_key=self.api_key)
        
        # Models
        self.llm_name = "models/gemini-1.5-flash"
        self.embedding_model_name = "models/text-embedding-004"
        
        # 2. Initialize ChromaDB (Persistent)
        self.db_path = os.getenv("CHROMA_DB_PATH", "./.chromadb")
        self.chroma_client = chromadb.PersistentClient(path=self.db_path)

        # 3. Initialize Tavily
        self.tavily_api_key = os.getenv("TAVILY_API_KEY")
        self.tavily = TavilyClient(api_key=self.tavily_api_key) if self.tavily_api_key else None

        # 4. Global LlamaIndex Settings
        Settings.llm = self.get_llama_llm()
        Settings.embed_model = self.get_llama_embeddings()

    def get_llm(self, model_name: str = None):
        """Returns the GenerativeModel instance (Raw SDK)."""
        return genai.GenerativeModel(model_name or self.llm_name)

    def get_llama_llm(self, model_name: str = "models/gemini-1.5-flash") -> Gemini:
        """Returns LlamaIndex Gemini LLM."""
        return Gemini(model=model_name, api_key=self.api_key)

    def get_llama_embeddings(self) -> GeminiEmbedding:
        """Returns LlamaIndex Gemini Embeddings."""
        return GeminiEmbedding(model_name=self.embedding_model_name, api_key=self.api_key)

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Raw SDK embeddings."""
        response = genai.embed_content(
            model=self.embedding_model_name,
            content=texts,
            task_type="retrieval_document"
        )
        return response['embedding']

    def get_query_embedding(self, query: str) -> List[float]:
        """Raw SDK query embedding."""
        response = genai.embed_content(
            model=self.embedding_model_name,
            content=query,
            task_type="retrieval_query"
        )
        return response['embedding']

    def get_collection(self, name: str):
        """Helper to create or get a ChromaDB collection."""
        return self.chroma_client.get_or_create_collection(name=name)

    def get_tavily_search(self, query: str, max_results: int = 5) -> List[Dict[str, Any]]:
        """Executes a Tavily search if the API key is present."""
        if not self.tavily:
            return [{"content": "Tavily API key not provided.", "url": ""}]
        
        response = self.tavily.search(query=query, max_results=max_results)
        return response.get("results", [])

# Singleton global instance
provider = Provider()
