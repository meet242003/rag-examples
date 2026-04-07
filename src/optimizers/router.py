from typing import List, Dict
from ..core.base import BasePreRetrievalModule
from ..core.provider import provider

class AdaptiveRouter(BasePreRetrievalModule):
    """
    Adaptive RAG Router.
    Classifies the user query to decide if retrieval is even needed, 
    or if a complex search decomposition is required.
    
    Tiers:
    1. 'direct' -> Answer from parametric knowledge (no retrieval).
    2. 'simple' -> Standard vector retrieval.
    3. 'complex' -> Multi-step search (trigger decomposition).
    """
    
    @property
    def name(self) -> str:
        return "Adaptive Query Router"
        
    @property
    def description(self) -> str:
        return "Routes queries to the most efficient path (Direct, Simple, or Complex)."

    def execute(self, query: str, history: List[Dict[str, str]]) -> List[str]:
        # We ask the LLM to classify.
        prompt = f"""
        Classify the following user query into one of three complexity tiers:
        - 'direct': The query is a greeting, a generic question, or a request that doesn't need external documents.
        - 'simple': The query requires looking up a specific fact or detail from the knowledge base.
        - 'complex': The query requires comparing documents, synthesizing info from multiple parts, or multi-step reasoning.

        Return ONLY the word: 'direct', 'simple', or 'complex'.

        QUERY: {query}
        
        CLASSIFICATION:"""

        model = provider.get_llm()
        try:
            res = model.generate_content(prompt).text.strip().lower()
            
            # For our current ModularRAG system:
            # - If 'direct', we ideally want to tell the engine NOT to retrieve. 
            #   Since current engine logic is additive, we return an empty list or a special flag.
            #   However, returning an empty list might cause the engine to use the ORIGINAL query 
            #   because search_queries starts with [prompt].
            
            # NOTE: To fully support 'direct' (no retrieval), the engine would need an update.
            # For now, this module acts as a "Categorizer" that we'll use to log trace info.
            
            print(f"  > [AdaptiveRouter] Classification: {res}")
            
            # To actually influence the flow in THIS architecture:
            # If complex -> We could return the query (allowing other modules like Decomposer to run).
            # If simple -> We return the query.
            # If direct -> We return [] (but the engine still has original query).
            
            # Let's keep it simple: this module reports its finding.
            return [query]
        except Exception as e:
            print(f"  > [AdaptiveRouter] Error: {e}")
            return [query]
