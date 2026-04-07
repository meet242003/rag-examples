from typing import List, Dict, Any
from ..core.base import BasePostRetrievalModule
from ..core.provider import provider

class ParentDocumentExpander(BasePostRetrievalModule):
    """
    Small-to-Big Retrieval Optimization.
    Replaces retrieved 'child' chunks with their larger 'parent' documents.
    This provides the LLM with massive context while maintaining precise search.
    """
    
    @property
    def name(self) -> str:
        return "Parent-Document Expansion"
        
    @property
    def description(self) -> str:
        return "Replaces retrieved snippets with their full parent context (Small-to-Big)."

    def execute(self, query: str, chunks: List[str], metadata: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        parent_store = provider.get_parents_collection()
        
        # 1. Identify unique parent IDs from the retrieved children
        parent_ids = list(set([m.get("parent_id") for m in metadata if m.get("parent_id")]))
        
        if not parent_ids:
            # Fallback: if no parent IDs found, just return original chunks
            return [ {"content": c, "metadata": m} for c, m in zip(chunks, metadata) ]
            
        # 2. Fetch the full parent text for these IDs
        print(f"  > [ParentExpander] Expanding {len(metadata)} children into {len(parent_ids)} parents...")
        parents = parent_store.get(ids=parent_ids)
        
        # Map IDs to content for quick lookup
        parent_map = { pid: doc for pid, doc in zip(parents['ids'], parents['documents']) }
        
        # 3. Build the final results (Unique parents)
        final_results = []
        for pid in parent_ids:
            if pid in parent_map:
                final_results.append({
                    "content": parent_map[pid],
                    "metadata": {"source": "Parent Store", "parent_id": pid}
                })
        
        return final_results
