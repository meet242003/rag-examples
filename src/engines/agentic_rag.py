import os
from typing import List, Dict, Any, Union, Generator
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse, BasePreRetrievalModule, BasePostRetrievalModule, BaseRetrievalModule
from ..retrievers.vector_retriever import VectorRetriever
from ..core.provider import provider

class AgenticRAG(BaseRAG):
    """
    Agentic RAG.
    Instead of a linear pipeline, an autonomous model uses 'tools' (like search)
    to answer the query. It can loop, evaluate its own progress, and decide 
    when it has enough information.
    """
    
    def __init__(self, collection_name: str = "agentic_rag_storage"):
        self.provider = provider
        self.collection = self.provider.get_collection(collection_name)
        self.retriever = VectorRetriever() # Default retriever for the tool
        
    @property
    def name(self) -> str:
        return "Autonomous Agentic RAG"

    def ingest(self, file_path_or_dir: str):
        """Standard ingestion (reuse ModularRAG logic later if needed)"""
        # For simplicity, we just use a basic chunking for the agent
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        child_docs = []
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                # Simple chunking
                chunks = [content[i:i+2000] for i in range(0, len(content), 1800)]
                for idx, chunk in enumerate(chunks):
                    child_docs.append({
                        "id": f"{f.name}_{idx}",
                        "content": chunk,
                        "metadata": {"source": str(f)}
                    })
        
        # Store
        contents = [b["content"] for b in child_docs]
        ids = [b["id"] for b in child_docs]
        metadatas = [b["metadata"] for b in child_docs]
        embeddings = self.provider.get_embeddings(contents)
        self.collection.add(documents=contents, embeddings=embeddings, metadatas=metadatas, ids=ids)
        print(f"  > [AgenticRAG] Ingested {len(child_docs)} chunks.")

    def _retrieve_tool(self, query: str) -> str:
        """The tool that the agent can call."""
        print(f"    - Agent is executing search: '{query}'")
        results = self.retriever.execute([query], self.collection, limit=3)
        context = ""
        for i, r in enumerate(results):
            context += f"[Search Result {i+1}]: {r['content']}\n"
        return context if context else "No relevant information found."

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        The Agentic Loop.
        1. Agent thinks.
        2. Agent decides to search or answer.
        3. Agent evaluates answer.
        """
        model = self.provider.get_llm(model_name="gemini-1.5-pro") # Using Pro for better tool use
        
        # We simulate reasoning with an scratchpad
        system_instructions = """
        You are an Autonomous Research Assistant.
        Your goal is to answer the user's question using the internal document search tool.
        You can search multiple times if needed to find the full answer.
        
        PROCESS:
        1. THOUGHT: Describe what you need to find.
        2. ACTION: JSON command to call the search tool. Example: {"action": "search", "query": "your search term"}
        3. OBSERVATION: The tool output will be provided here.
        4. ANSWER: Once you have enough info, provide the final answer starting with 'FINAL ANSWER:'.
        """

        current_prompt = f"USER QUESTION: {prompt}\n\nTHOUGHT:"
        
        # Tracking for the trace
        retrieved_chunks = []
        search_queries = []
        
        # Max steps to prevent infinite loops
        for step in range(3):
            # 1. Ask the model for the next step (thought/action)
            res = model.generate_content(system_instructions + "\n" + current_prompt).text
            # Basic parsing of the model's text for action
            if "FINAL ANSWER:" in res:
                ans_text = res.split("FINAL ANSWER:")[1].strip()
                break
                
            # Try to find a JSON action block
            try:
                # Naive JSON extract
                start = res.find("{")
                end = res.rfind("}") + 1
                if start != -1 and end != 0:
                    action_json = json.loads(res[start:end])
                    if action_json.get("action") == "search":
                        query_term = action_json.get("query", prompt)
                        search_queries.append(query_term)
                        # Execute "Tool"
                        obs = self._retrieve_tool(query_term)
                        retrieved_chunks.append(obs)
                        
                        # Add to the running prompt
                        current_prompt += f"{res}\nOBSERVATION: {obs}\nTHOUGHT:"
                    else:
                        break
                else:
                    # Model didn't use JSON? Try to just take what we have
                    break
            except Exception as e:
                print(f"Error in agent loop: {e}")
                break
        else:
            # Loop ended without FINAL ANSWER
            ans_text = "I attempted to research but couldn't reach a final conclusion."

        # Since we are returning a generator (for the UI stream)
        def generate_ans():
            yield ans_text

        return RAGResponse(
            answer=generate_ans(),
            sources=["Search Tool"],
            retrieved_chunks=retrieved_chunks,
            metadata={
                "steps": step + 1,
                "search_queries_used": search_queries,
                "is_agentic": True
            }
        )
