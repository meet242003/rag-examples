import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json
import numpy as np
from sklearn.cluster import KMeans

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

# LlamaIndex Imports
from llama_index.core import Document, VectorStoreIndex, SummaryIndex
from llama_index.core.schema import IndexNode

class RAPTOR(BaseRAG):
    """
    RAPTOR: Recursive Abstractive Processing for Tree-Organized Retrieval.
    Clusters documents/chunks at multiple levels and generates summaries for each cluster.
    Enables retrieval across different levels of abstraction.
    """
    
    def __init__(self, collection_name: str = "raptor_llama"):
        self.provider = provider
        self.levels = {} # Level -> List of summaries
        self.index = None # Final index containing all segments + summaries
        
    @property
    def name(self) -> str:
        return "RAPTOR (Universal Tree Summaries)"

    def ingest(self, file_path_or_dir: str):
        """
        1. Load documents and chunk them (Level 0).
        2. Cluster Level 0 chunks and summarize clusters (Level 1).
        3. Repeat until we have a root summary.
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        all_nodes = []
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                # Simple fixed-size chunking for base level
                chunks = [content[i:i+2000] for i in range(0, len(content), 1800)]
                for idx, chunk in enumerate(chunks):
                    all_nodes.append(Document(text=chunk, metadata={"source": f.name, "level": 0}))

        current_nodes = all_nodes
        level = 1
        max_levels = 3 # To prevent infinite recursion
        
        while len(current_nodes) > 3 and level < max_levels:
            print(f"  > [RAPTOR] Clustering Level {level-1} nodes...")
            # 1. Get embeddings for current nodes
            texts = [n.text for n in current_nodes]
            embeddings = np.array(self.provider.get_embeddings(texts))
            
            # 2. Cluster (using simple KMeans for demo)
            num_clusters = max(1, len(current_nodes) // 5)
            kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
            clusters = kmeans.fit_predict(embeddings)
            
            # 3. Summarize Clusters
            level_summaries = []
            for cluster_id in range(num_clusters):
                cluster_nodes = [current_nodes[i] for i in range(len(current_nodes)) if clusters[i] == cluster_id]
                cluster_text = "\n\n".join([n.text[:1000] for n in cluster_nodes]) # Sample text
                
                print(f"    - Summarizing cluster {cluster_id} for level {level}...")
                summary_prompt = f"Summarize the following related snippets from a document into a concise overview.\n\nTEXT:\n{cluster_text}\n\nSUMMARY:"
                summary_text = self.provider.get_llm().generate_content(summary_prompt).text
                
                level_summaries.append(Document(
                    text=summary_text, 
                    metadata={"source": "Cluster Summary", "level": level, "cluster": cluster_id}
                ))
            
            self.levels[level] = level_summaries
            all_nodes.extend(level_summaries)
            current_nodes = level_summaries
            level += 1

        # 4. Final Vector Index over ALL nodes (leafs + summaries)
        self.index = VectorStoreIndex.from_documents(all_nodes)
        print(f"  > [RAPTOR] Engine ready with {len(all_nodes)} total nodes across {level} levels.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Retrieves across levels and generates answer.
        """
        if not self.index:
            return RAGResponse(answer=iter(["Index empty."]), sources=[], retrieved_chunks=[])

        query_engine = self.index.as_query_engine(similarity_top_k=5)
        response = query_engine.query(prompt)
        
        # Determine which levels were retrieved
        retrieved_levels = []
        for node in response.source_nodes:
            retrieved_levels.append(node.metadata.get("level", 0))

        def generate():
            yield response.response

        return RAGResponse(
            answer=generate(),
            sources=[n.metadata.get("source", "Unknown") for n in response.source_nodes],
            retrieved_chunks=[n.text for n in response.source_nodes],
            metadata={
                "tree_levels_retrieved": list(set(retrieved_levels)),
                "total_nodes_scanned": len(response.source_nodes)
            }
        )
