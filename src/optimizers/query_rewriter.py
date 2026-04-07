from typing import List, Dict
from ..core.base import BasePreRetrievalModule
from ..core.provider import provider

class QueryRewriter(BasePreRetrievalModule):
    """
    Standard Query Rewriting module.
    Uses conversation history to turn a follow-up ("what about him?") into a 
    standalone search query ("what about [PERSON_NAME]?").
    """
    
    @property
    def name(self) -> str:
        return "Contextual Query Rewriting"
        
    @property
    def description(self) -> str:
        return "Rewrites follow-up questions to be standalone based on chat history."

    def execute(self, query: str, history: List[Dict[str, str]]) -> List[str]:
        # If no history, return original query as a single-item list
        if not history or len(history) == 0:
            return [query]
            
        history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history[-3:]]) # last 3 turns
        prompt = f"""
Given the following conversation history and a follow-up question, rewrite the follow-up question to be a standalone search query.
If the follow-up question is already standalone, return it as is. Do not include any extra text.

HISTORY:
{history_str}

FOLLOW-UP QUESTION: {query}

STANDALONE SEARCH QUERY:"""

        model = provider.get_llm()
        try:
            res = model.generate_content(prompt).text.strip()
            return [res] if res else [query]
        except Exception as e:
            print(f"  > [QueryRewriter] Error: {e}")
            return [query]
