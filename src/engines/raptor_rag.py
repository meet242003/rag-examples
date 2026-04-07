import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse, BaseRetrievalModule
from ..retrievers.vector_retriever import VectorRetriever
from ..core.provider import provider

class RAPTOR(BaseRAG):
    """
    RAPTOR (Recursive Abstractive Processing for Tree-Organized Retrieval).
    Builds a hierarchical tree of summaries bottom-up.
    - Level 0: Raw chunks (leaf nodes).
    - Level 1: Summaries of Level 0 clusters.
    - Level 2: Summaries of Level 1 clusters (recursively until root).
    
    This allows retrieval to capture both granular details AND high-level thematic context.
    """
    
    def __init__(self, collection_name: str = "raptor_storage"):
        self.provider = provider
        self.collection = self.provider.get_collection(collection_name)
        self.retriever = VectorRetriever()
        
    @property
    def name(self) -> str:
        return "RAPTOR (Tree-Summarized) RAG"

    def _get_summary(self, chunks: List[str]) -> str:
        """Uses LLM to summarize a group of chunks."""
        combined_text = "\n\n".join(chunks)
        prompt = f"""
        Summarize the following document snippets into a concise, high-level overview (2-3 sentences).
        Focus on the main themes and key facts presented.
        
        SNIPPETS:
        {combined_text[:6000]}
        
        SUMMARY:"""
        try:
            model = self.provider.get_llm()
            return model.generate_content(prompt).text.strip()
        except:
            return "Summary unavailable."

    def ingest(self, file_path_or_dir: str):
        """
        1. Create raw chunks.
        2. Group/Cluster chunks (Batches of 5 for this demo).
        3. Summarize clusters to create Level 1.
        4. Repeat if needed (simplified to two levels here).
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        all_child_docs = []
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                # Level 0 (Raw Chunks)
                raw_chunks = [content[i:i+1500] for i in range(0, len(content), 1200)]
                for idx, chunk in enumerate(raw_chunks):
                    all_child_docs.append({
                        "id": f"{f.name}_L0_{idx}",
                        "content": chunk,
                        "metadata": {"source": str(f), "level": 0}
                    })
                
                # Level 1 (Summaries)
                if len(raw_chunks) > 1:
                    print(f"  > [RAPTOR] Building Level 1 Summaries for {f.name}...")
                    # Batch chunks into groups of 4 for summarization
                    for cluster_idx in range(0, len(raw_chunks), 4):
                        cluster = raw_chunks[cluster_idx : cluster_idx + 4]
                        summary = self._get_summary(cluster)
                        all_child_docs.append({
                            "id": f"{f.name}_L1_{cluster_idx//4}",
                            "content": f"[SUMMARY OF SECTION]: {summary}",
                            "metadata": {"source": str(f), "level": 1}
                        })
        
        # Store everything (raw + summaries) in the same vector space
        print(f"  > Embedding {len(all_child_docs)} tree nodes (raw + summaries)...")
        contents = [b["content"] for b in all_child_docs]
        ids = [b["id"] for b in all_child_docs]
        metadatas = [b["metadata"] for b in all_child_docs]
        embeddings = self.provider.get_embeddings(contents)
        self.collection.add(documents=contents, embeddings=embeddings, metadatas=metadatas, ids=ids)

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """Standard retrieval across the tree."""
        # Because summaries and raw chunks are both in the vector store, 
        # semantic search will naturally find relevant summaries for broad questions 
        # and granular chunks for specific facts.
        results = self.retriever.execute([prompt], self.collection, limit=6)
        
        context = ""
        levels_seen = []
        for i, r in enumerate(results):
            lvl = r['metadata'].get('level', 0)
            levels_seen.append(lvl)
            prefix = "[DETAIL]" if lvl == 0 else "[THEME]"
            context += f"({prefix}) {r['content']}\n---\n"

        system_prompt = f"""
        You are a RAPTOR-enhanced AI. You have access to both granular details AND 
        high-level thematic summaries retrieved from a tree structure.
        Use this context to answer accurately. 
        
        CONTEXT:
        {context}
        
        QUESTION: {prompt}
        
        ANSWER:"""
        
        model = self.provider.get_llm()
        response_stream = model.generate_content(system_prompt, stream=True)
        
        def generate():
            for chunk in response_stream:
                yield chunk.text

        return RAGResponse(
            answer=generate(),
            sources=list(set([r['metadata']['source'] for r in results])),
            retrieved_chunks=[r['content'] for r in results],
            metadata={"tree_levels_retrieved": levels_seen}
        )
