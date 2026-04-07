from typing import List, Dict, Any
from ..core.base import BasePostRetrievalModule
from ..core.provider import provider

class CorrectiveRAG(BasePostRetrievalModule):
    """
    Corrective RAG (CRAG).
    Evaluates the quality of retrieved chunks before they reach the LLM.
    If chunks are 'unreliable' or 'noisy', it can signal a need for fallback 
    (though in this demo, it primarily filters and flags).
    """

    @property
    def name(self) -> str:
        return "Corrective RAG (CRAG)"

    @property
    def description(self) -> str:
        return "Evaluates and filters retrieved chunks based on their relevance to the query."

    def execute(self, query: str, chunks: List[str], metadata: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not chunks:
            return []

        # We ask a 'Judge' model to score each chunk.
        # To save latency, we batch them or do a single check.
        # For this modular demo, we'll ask for a relevance verdict for the set.
        
        context_block = ""
        for i, c in enumerate(chunks):
            context_block += f"---\nCHUNK {i}:\n{c}\n"

        prompt = f"""
        You are a quality controller for a RAG system. 
        Evaluate the relevance of the following retrieved chunks to the user's query.
        For each chunk, determine if it is:
        - 'RELEVANT': Directly helps answer the question.
        - 'AMBIGUOUS': Might be related but missing key details.
        - 'IRRELEVANT': Not related at all.

        USER QUERY: {query}

        RETRIEVED CHUNKS:
        {context_block}

        Return your verdict in a JSON-like list of strings, for example: ["RELEVANT", "IRRELEVANT", "AMBIGUOUS"]
        Keep the order exactly as provided.
        """

        model = provider.get_llm()
        try:
            res = model.generate_content(prompt).text.strip()
            # Basic parsing
            import json
            if res.startswith("```json"):
                res = res[7:-3].strip()
            elif res.startswith("```"):
                res = res[3:-3].strip()
            
            verdicts = json.loads(res)
            
            final_selection = []
            for i, verdict in enumerate(verdicts):
                if i >= len(chunks): break
                
                # We keep Relevant and Ambiguous, discard Irrelevant
                if verdict in ["RELEVANT", "AMBIGUOUS"]:
                    final_selection.append({
                        "content": chunks[i],
                        "metadata": {**metadata[i], "crag_verdict": verdict}
                    })
            
            print(f"  > [CRAG] Kept {len(final_selection)}/{len(chunks)} chunks.")
            return final_selection
            
        except Exception as e:
            print(f"  > [CRAG] Error during evaluation: {e}")
            # Fallback: return everything if we can't judge
            return [{"content": c, "metadata": m} for c, m in zip(chunks, metadata)]
