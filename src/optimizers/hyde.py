from typing import List, Dict
from ..core.base import BasePreRetrievalModule
from ..core.provider import provider

class HyDEModule(BasePreRetrievalModule):
    """
    Hypothetical Document Embedding (HyDE).
    Generates a 'hypothetical answer' to the user question, 
    and then uses that answer to retrieve similar real document chunks.
    This helps when user queries are short or use different vocabulary than the docs.
    """
    
    @property
    def name(self) -> str:
        return "HyDE (Hypothetical Answer)"
        
    @property
    def description(self) -> str:
        return "Generates a hypothetical answer to use for search, improving semantic matching."

    def execute(self, query: str, history: List[Dict[str, str]]) -> List[str]:
        # HYDE Prompts usually ask for a factual, helpful, short answer.
        prompt = f"""
        Please write a brief, factual, and informative answer to the following question. 
        Do not acknowledge the user or use phrases like 'based on the information provided.'
        This answer will be used for searching for similar real document chunks, 
        so focus on the most likely keywords and facts.

        QUESTION: {query}
        
        HYPOTHETICAL ANSWER:"""

        model = provider.get_llm()
        try:
            # We generate the hypothetical answer
            res = model.generate_content(prompt).text.strip()
            # We return BOTH the original query and the hypothetical answer to ensure we don't 'miss' 
            # if the model hallucinates wildly. This is a common safety pattern.
            return [query, res] if res else [query]
        except Exception as e:
            print(f"  > [HyDEModule] Error: {e}")
            return [query]
