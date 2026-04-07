from typing import List, Dict
from ..core.base import BasePreRetrievalModule
from ..core.provider import provider

class MultiQueryExpansion(BasePreRetrievalModule):
    """
    Search Query Expansion.
    Instead of one potentially vague search query, generate 3-4 different 
    keyword-heavy variations to maximize coverage in vector space.
    """
    
    @property
    def name(self) -> str:
        return "Multi-Query Retrieval"
        
    @property
    def description(self) -> str:
        return "Generates 3 variations of the search query to improve retrieval coverage."

    def execute(self, query: str, history: List[Dict[str, str]] = None) -> List[str]:
        # Multi-query expects a search query, possibly already rewritten
        prompt = f"""
You are an AI assistant. Given a user query, generate 3 alternative search queries 
that are more descriptive and use relevant technical keywords. These queries 
will be used to search a vector database.

Return only the 3 new queries, one per line. Do not include anything else.

USER QUERY: {query}

ALTERNATIVE SEARCH QUERIES:"""

        model = provider.get_llm()
        queries = [query] # ALWAYS include original
        
        try:
            res = model.generate_content(prompt).text.strip()
            # Split and clean the variations
            variations = [line.strip().replace("- ", "").replace("1. ", "").replace("2. ", "").replace("3. ", "") for line in res.split("\n") if line.strip()]
            queries.extend(variations[:3]) # Limit to 3 extra
            print(f"  > [MultiQueryExpansion] Generated {len(queries)-1} variations.")
        except Exception as e:
            print(f"  > [MultiQueryExpansion] Error: {e}")
            
        return list(set(queries)) # Unique queries
