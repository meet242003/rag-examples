import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

# LlamaIndex Imports
from llama_index.core import SimpleDirectoryReader, KnowledgeGraphIndex, StorageContext, Document
from llama_index.core.graph_stores import SimpleGraphStore

class GraphRAG(BaseRAG):
    """
    Graph-Enhanced RAG using LlamaIndex KnowledgeGraphIndex.
    Builds a Knowledge Graph by extracting entities and relationships.
    Enables retrieval that traverses the graph to find non-obvious connections.
    """
    
    def __init__(self, collection_name: str = "graph_rag_llama"):
        self.provider = provider
        self.graph_store = SimpleGraphStore()
        self.storage_context = StorageContext.from_defaults(graph_store=self.graph_store)
        self.index = None
        
    @property
    def name(self) -> str:
        return "Graph-Enhanced RAG (LlamaIndex)"

    def ingest(self, file_path_or_dir: str):
        """Builds Knowledge Graph from documents."""
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        documents = []
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                documents.append(Document(text=content, metadata={"source": f.name}))

        if documents:
            # Create Knowledge Graph Index
            self.index = KnowledgeGraphIndex.from_documents(
                documents,
                storage_context=self.storage_context,
                max_triplets_per_chunk=3,
                llm=self.provider.get_llama_llm(model_name="models/gemini-1.5-flash"),
                embed_model=self.provider.get_llama_embeddings(),
                include_embeddings=True
            )
        print(f"  > [GraphRAG] KG Index built with {len(documents)} documents.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Retrieves using KG traversal and answers.
        """
        if not self.index:
            return RAGResponse(
                answer=iter(["No documents ingested yet. Please ingest data first."]),
                sources=[],
                retrieved_chunks=[]
            )

        query_engine = self.index.as_query_engine(
            include_text=True,
            response_mode="tree_summarize",
            embedding_mode="hybrid",
            similarity_top_k=5
        )
        
        response = query_engine.query(prompt)
        
        # Extract metadata from LlamaIndex for trace
        # LlamaIndex stores triplets and nodes in source_nodes
        extracted_entities = []
        if hasattr(response, "source_nodes"):
            for node in response.source_nodes:
                # In KG index, source nodes might contain triplet info in metadata
                pass

        def generate():
            yield response.response

        return RAGResponse(
            answer=generate(),
            sources=[n.metadata.get("source", "Unknown") for n in response.source_nodes],
            retrieved_chunks=[n.text for n in response.source_nodes],
            metadata={
                "extracted_entities": ["KG Traversal Active"], # Simplified for demo
                "matched_nodes": [n.node_id for n in response.source_nodes[:3]]
            }
        )
