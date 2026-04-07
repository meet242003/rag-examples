from typing import List, Dict, Any
from ..core.base import BaseRetrievalModule
from ..core.provider import provider

class HybridRetriever(BaseRetrievalModule):
    """
    Search combining Vector (Semantic) + Keyword (Exact-Match).
    Merged using Rank Reciprocal Fusion (RRF).
    """
    
    @property
    def name(self) -> str:
        return "Hybrid (Vector + Keyword) Search"
        
    @property
    def description(self) -> str:
        return "Combines semantic search with exact keyword matching via RRF."

    def execute(self, queries: List[str], collection: Any, limit: int = 10) -> List[Dict[str, Any]]:
        # 1. VECTOR SEARCH (Standard Semantic lookup)
        vector_results = []
        for q in queries:
            q_vec = provider.get_query_embedding(q)
            results = collection.query(query_embeddings=[q_vec], n_results=limit)
            for i, doc_id in enumerate(results['ids'][0]):
                vector_results.append({
                    "id": doc_id, 
                    "content": results['documents'][0][i], 
                    "metadata": results['metadatas'][0][i]
                })

        # 2. KEYWORD SEARCH (Specific terms lookup)
        # We'll use the first query to extract important keywords
        keyword_results = []
        try:
            # Extract distinct keywords like "v1.2.3" or "acronym"
            prompt = f"Extract only the 3 most important unique technical keywords or literal terms from this query. Return them only as a comma separated list. QUERY: '{queries[0]}'"
            keywords_raw = provider.get_llm().generate_content(prompt).text.strip()
            keywords = [k.strip() for k in keywords_raw.split(",") if k.strip()]
            print(f"  > [Hybrid] Extracted keywords for Sparse search: {keywords}")
            
            # Simple keyword match across ChromaDB
            kw_searches = collection.query(
                query_texts=keywords, # Chroma's convenient text lookup
                n_results=limit
            )
            
            for i in range(len(kw_searches['ids'])): # Each keyword has a list
                for j, doc_id in enumerate(kw_searches['ids'][i]):
                    keyword_results.append({
                        "id": doc_id, 
                        "content": kw_searches['documents'][i][j], 
                        "metadata": kw_searches['metadatas'][i][j]
                    })
        except Exception as e:
            print(f"  > [Hybrid] Keyword lookup failed: {e}")

        # 3. MERGE USING RRF (Rank Reciprocal Fusion)
        def rrf_score(results_list: List[Dict]):
            """Creates a map of ID -> RRF Score based on rank."""
            score_map = {}
            for rank, item in enumerate(results_list):
                doc_id = item["id"]
                # 60 is the traditional 'constant' for RRF
                score = 1.0 / (60 + (rank + 1))
                if doc_id in score_map:
                    score_map[doc_id]["score"] += score
                else:
                    score_map[doc_id] = {"item": item, "score": score}
            return score_map

        vector_scores = rrf_score(vector_results)
        keyword_scores = rrf_score(keyword_results)
        
        # Combine maps
        master_map = vector_scores
        for doc_id, data in keyword_scores.items():
            if doc_id in master_map:
                master_map[doc_id]["score"] += data["score"]
            else:
                master_map[doc_id] = data
                
        # Sort by final fused score
        sorted_results = sorted(master_map.values(), key=lambda x: x["score"], reverse=True)
        
        # Select top-k and return
        final_list = [r["item"] for r in sorted_results[:limit]]
        print(f"  > [Hybrid] Merged results. Found {len(vector_results)} semantic and {len(keyword_results)} keyword potential matches.")
        
        return final_list
