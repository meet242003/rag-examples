from typing import List, Dict, Any
from ..core.base import BaseRetrievalModule
from ..core.provider import provider

class VectorRetriever(BaseRetrievalModule):
    """
    Standard semantic search using only vector embeddings.
    """
    @property
    def name(self) -> str:
        return "Vector Similarity Search"
        
    @property
    def description(self) -> str:
        return "Standard dense retrieval using Google Embeddings."

    def execute(self, queries: List[str], collection: Any, limit: int = 5) -> List[Dict[str, Any]]:
        all_results = []
        seen_ids = set()
        
        # We fetch results for each query variation
        for q in queries:
            q_vec = provider.get_query_embedding(q)
            results = collection.query(
                query_embeddings=[q_vec],
                n_results=limit
            )
            
            for i, doc_id in enumerate(results['ids'][0]):
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    all_results.append({
                        "content": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i],
                        "id": doc_id,
                        "score": results['distances'][0][i] if 'distances' in results else 0
                    })
        
        return all_results[:limit] if len(queries) == 1 else all_results
