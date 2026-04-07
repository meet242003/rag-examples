from typing import List, Dict, Any
from ..core.base import BasePostRetrievalModule
from ..core.provider import provider

class LLMReranker(BasePostRetrievalModule):
    """
    Standard Re-ranking module.
    Takes 10-20 retrieved chunks and uses a small LLM model or 
    a cheap Gemini call to pick the most relevant 5.
    """
    
    @property
    def name(self) -> str:
        return "LLM Search Re-ranking"
        
    @property
    def description(self) -> str:
        return "Filters the top 10 similarity results to the most relevant 5 for the query using a second lookup."

    def execute(self, query: str, chunks: List[str], metadata: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        # Take the input chunks and combine into a single prompt for filtering
        if len(chunks) <= 5:
            # Nothing to re-rank if we don't have enough chunks
            return [ {"content": c, "metadata": m} for c, m in zip(chunks, metadata) ]

        # Build prompt for re-ranking
        context_str = ""
        for i, chunk in enumerate(chunks):
            context_str += f"[ID: {i}]\n{chunk}\n---\n"

        prompt = f"""
You are a relevance judge. Given a user query and a numbered list of text snippets, 
identify the TOP 5 most relevant snippet IDs that help answer the query directly.

Return only the 5 IDs, separated by commas. Do not include any other text.
If there are fewer than 5 relevant snippets, return only those IDs.

USER QUERY: {query}

SNIPPETS:
{context_str}

RELEVANT SNIPPET IDS (Top 5):"""

        model = provider.get_llm()
        top_ids = []
        
        try:
            res = model.generate_content(prompt).text.strip()
            # Parse IDs like "0, 4, 12, 1"
            top_ids = [int(id.strip()) for id in res.split(",") if id.strip().isdigit()]
            print(f"  > [LLMReranker] Filtered down to {len(top_ids)} relevant chunks.")
        except Exception as e:
            print(f"  > [LLMReranker] Parsing failed or error: {e}")
            # Fallback: take first 5
            top_ids = list(range(min(5, len(chunks))))
            
        # Return the actual chunk objects
        results = []
        for idx in top_ids[:5]: # Hard cap at 5
            if 0 <= idx < len(chunks):
                results.append({"content": chunks[idx], "metadata": metadata[idx]})
        
        return results
