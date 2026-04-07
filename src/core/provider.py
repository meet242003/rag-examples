import os
import chromadb
import google.generativeai as genai
from dotenv import load_dotenv
from typing import List, Optional

load_dotenv()

class Provider:
    """
    Central provider to initialize Google Gemini and ChromaDB.
    """
    
    def __init__(self):
        # 1. Initialize Google AI
        self.api_key = os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Error: GOOGLE_API_KEY not found in environment.")
            
        genai.configure(api_key=self.api_key)
        
        # We specify our models
        self.llm_name = "gemini-1.5-flash"
        self.embedding_model_name = "models/text-embedding-004"
        
        # 2. Initialize ChromaDB (Persistent)
        self.db_path = os.getenv("CHROMA_DB_PATH", "./.chromadb")
        self.chroma_client = chromadb.PersistentClient(path=self.db_path)

    def get_llm(self):
        """Returns the GenerativeModel instance."""
        return genai.GenerativeModel(self.llm_name)

    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Directly calls Google GenAI to get embeddings for a list of texts.
        This provides a clear view of how text is vectorized.
        """
        response = genai.embed_content(
            model=self.embedding_model_name,
            content=texts,
            task_type="retrieval_document" # Type 'queries' or 'document'
        )
        return response['embedding']

    def get_query_embedding(self, query: str) -> List[float]:
        """Gets embedding for a single query."""
        response = genai.embed_content(
            model=self.embedding_model_name,
            content=query,
            task_type="retrieval_query"
        )
        return response['embedding']

    def get_collection(self, name: str):
        """Helper to create or get a ChromaDB collection for vector search."""
        return self.chroma_client.get_or_create_collection(name=name)

    def get_parents_collection(self, name: str = "parent_docs_store"):
        """Separate collection specifically for storing large parent snippets (non-vectorized)."""
        return self.chroma_client.get_or_create_collection(name=name)

# Singleton global instance
provider = Provider()
