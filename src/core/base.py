from typing import List, Optional, Dict, Any, Union, Generator
from dataclasses import dataclass, field

@dataclass
class RAGResponse:
    """
    Standard response object for any RAG engine.
    Supports both complete answers and streaming generators.
    """
    answer: Union[str, Generator[str, None, None]]
    sources: List[str] = field(default_factory=list)
    retrieved_chunks: List[str] = field(default_factory=list) 
    metadata: Dict[str, Any] = field(default_factory=dict)

from abc import ABC, abstractmethod

class RAGModule(ABC):
    """
    Base class for any RAG enhancement module.
    Each module should have a clear, single responsibility.
    """
    @property
    @abstractmethod
    def name(self) -> str:
        """Friendly name for the module."""
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        """Brief explanation of what this optimization does."""
        pass

class BasePreRetrievalModule(RAGModule):
    """
    Transforms the user's initial prompt into search queries.
    (e.g., Query Rewriting, Multi-Query Expansion)
    """
    @abstractmethod
    def execute(self, query: str, history: List[Dict[str, str]]) -> List[str]:
        pass

class BaseRetrievalModule(RAGModule):
    """
    Handles the actual lookup from a database.
    (e.g., Vector Search, Keyword Search, Hybrid Search)
    """
    @abstractmethod
    def execute(self, queries: List[str], collection: Any, limit: int = 5) -> List[Dict[str, Any]]:
        pass

class BasePostRetrievalModule(RAGModule):
    """
    Filters, re-ranks, or expands retrieved chunks before generation.
    (e.g., Re-ranking, Context Compression, Parent-Document Expansion)
    """
    @abstractmethod
    def execute(self, query: str, chunks: List[str], metadata: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Returns a list of chunk objects (content + metadata)"""
        pass

class BaseRAG(ABC):
    """
    Abstract interface for all RAG architectures.
    This ensures we keep a consistent API for "plug and play" demonstrations.
    """
    
    @abstractmethod
    def ingest(self, file_path: str):
        """Processes and adds documents to the vector store."""
        pass
    
    @abstractmethod
    def query(self, prompt: str) -> RAGResponse:
        """Handles the retrieval and generation loop."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Returns the name of the RAG architecture."""
        pass
