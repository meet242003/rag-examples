from typing import List, Dict
import json
from ..core.base import BasePreRetrievalModule
from ..core.provider import provider

class QueryDecomposer(BasePreRetrievalModule):
    """
    Branch RAG (Decomposition).
    Splits a complex, multi-faceted question into smaller, 
    independent sub-queries that can be retrieved in parallel.
    """
    
    @property
    def name(self) -> str:
        return "Query Decomposition (Branch)"
        
    @property
    def description(self) -> str:
        return "Splits complex queries into 2-3 manageable sub-queries for parallel search."

    def execute(self, query: str, history: List[Dict[str, str]]) -> List[str]:
        # We prompt the LLM to generate a JSON list of sub-queries.
        prompt = f"""
        Given the following complex query, split it into 2-3 independent sub-queries 
        that would help answer the original request.
        Return ONLY a JSON list of strings.
        
        Example:
        Query: "How does the refund policy compare to last year's version?"
        Response: ["current refund policy", "2023 refund policy", "changes in refund rules"]

        QUERY: {query}
        
        JSON LIST RESPONSE:"""

        model = provider.get_llm()
        try:
            res = model.generate_content(prompt).text.strip()
            # Basic parsing of JSON
            # Sometimes models wrap in markdown code blocks
            if res.startswith("```json"):
                res = res[7:-3].strip()
            elif res.startswith("```"):
                res = res[3:-3].strip()
            
            sub_queries = json.loads(res)
            # Ensure it's a list of strings
            if isinstance(sub_queries, list):
                # We always add original query just in case decomposition missed something.
                if query not in sub_queries:
                    sub_queries.append(query)
                return sub_queries
            return [query]
        except Exception as e:
            print(f"  > [QueryDecomposer] Error: {e}")
            return [query]
