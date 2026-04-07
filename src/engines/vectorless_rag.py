import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

class VectorlessRAG(BaseRAG):
    """
    Vectorless RAG (PageIndex / Tree Index).
    Does NOT use embeddings. Instead, it builds a hierarchical 'Table of Contents' (ToC)
    of the document during ingestion.
    At query time, an LLM 'navigates' the ToC to find the relevant section, 
    then retrieves that content.
    """
    
    def __init__(self, collection_name: str = "vectorless_toc"):
        self.provider = provider
        self.toc_path = Path("toc_store.json")
        self.toc = self._load_toc()
        
    @property
    def name(self) -> str:
        return "Vectorless (Hierarchical) RAG"

    def _load_toc(self) -> Dict[str, Dict[str, str]]:
        if self.toc_path.exists():
            with open(self.toc_path, "r") as f:
                return json.load(f)
        return {}

    def _save_toc(self):
        with open(self.toc_path, "w") as f:
            json.dump(self.toc, f, indent=2)

    def ingest(self, file_path_or_dir: str):
        """
        Extract a hierarchical Table of Contents for each document.
        ToC: { "Section 1": "Content of section 1...", "Section 2": "Content..." }
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        model = self.provider.get_llm()
        
        for f in files:
            print(f"  > [VectorlessRAG] Building Table of Contents for {f.name}...")
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                
                # We take the first 8000 chars for ToC extraction in this demo
                prompt = f"""
                Analyze the following document and generate a structured Table of Contents.
                Divide the document into 4-6 major sections with descriptive titles.
                Return ONLY a JSON dictionary where keys are section titles and values are the text content of that section.
                
                TEXT:
                {content[:8000]}
                
                JSON ToC:"""
                
                try:
                    res = model.generate_content(prompt).text.strip()
                    if res.startswith("```json"): res = res[7:-3].strip()
                    elif res.startswith("```"): res = res[3:-3].strip()
                    
                    self.toc[f.name] = json.loads(res)
                except Exception as e:
                    print(f"    ! Error building ToC for {f.name}: {e}")
        
        self._save_toc()
        print(f"  > ToC store updated with {len(self.toc)} documents.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Step 1: LLM looks at the ToC (Titles Only) and picks the best sections.
        Step 2: Retrieve the content and answer.
        """
        model = self.provider.get_llm()
        
        # 1. Build a global ToC (just titles)
        global_toc_titles = {}
        for doc_name, sections in self.toc.items():
            global_toc_titles[doc_name] = list(sections.keys())

        navigation_prompt = f"""
        You are a Document Navigator. Given a question and a Table of Contents (ToC) 
        of a library, pick up to 2 sections that most likely contain the answer.
        Return ONLY a JSON list of section titles.
        
        QUESTION: {prompt}
        
        TABLE OF CONTENTS:
        {json.dumps(global_toc_titles, indent=2)}
        
        JSON SELECTION:"""

        try:
            res = model.generate_content(navigation_prompt).text.strip()
            if res.startswith("```json"): res = res[7:-3].strip()
            elif res.startswith("```"): res = res[3:-3].strip()
            
            selected_titles = json.loads(res)
            
            # Retrieve the content
            retrieved_chunks = []
            sources = []
            for doc_name, sections in self.toc.items():
                for title in selected_titles:
                    if title in sections:
                        retrieved_chunks.append(f"[{doc_name} — {title}]:\n{sections[title]}")
                        sources.append(doc_name)
            
            context = "\n\n".join(retrieved_chunks) if retrieved_chunks else "No matching sections found in ToC."
        except Exception as e:
            print(f"  ! Error during navigation: {e}")
            context = "Error retrieving sections from ToC."
            selected_titles = []
            sources = []

        # 3. Final Answer
        system_prompt = f"""
        You are a Vectorless RAG system. Answer the question using the following ToC-navigated sections.
        
        CONTEXT:
        {context}
        
        QUESTION: {prompt}
        
        ANSWER:"""
        
        response_stream = model.generate_content(system_prompt, stream=True)
        
        def generate():
            for chunk in response_stream:
                yield chunk.text

        return RAGResponse(
            answer=generate(),
            sources=sources,
            retrieved_chunks=retrieved_chunks,
            metadata={"navigation": selected_titles}
        )
