import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

# PageIndex Import
from pageindex import PageIndexClient

class VectorlessRAG(BaseRAG):
    """
    Vectorless RAG using the 'pageindex' library by VectifyAI.
    Builds a hierarchical reasoning-based index of documents.
    At query time, uses LLM reasoning to navigate the document structure
    without using vector embeddings.
    """
    
    def __init__(self, workspace: str = "./.pageindex_workspace"):
        self.provider = provider
        # Initialize PageIndex Client
        # It uses a local workspace for persistence
        self.client = PageIndexClient(workspace=workspace)
        self.doc_registry = {} # Filename -> doc_id mapping
        
    @property
    def name(self) -> str:
        return "Vectorless (PageIndex Library) RAG"

    def ingest(self, file_path_or_dir: str):
        """
        Ingests documents into the PageIndex reasoning engine.
        Converts text files to a format PageIndex can index if necessary.
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        for f in files:
            print(f"  > [VectorlessRAG] Library Indexing: {f.name}...")
            # PageIndex primarily targets structured docs like PDFs. 
            # For this demo, we can pass the path directly.
            try:
                doc_id = self.client.index(str(f))
                self.doc_registry[f.name] = doc_id
            except Exception as e:
                print(f"    ! Error indexing {f.name} with PageIndex: {e}")

        print(f"  > PageIndex library successfully indexed {len(self.doc_registry)} documents.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Reasoning-based Retrieval Protocol using PageIndex:
        1. Retrieve document structure (ToC/Nodes).
        2. Let the LLM decide which pages/sections to navigate.
        3. Retrieve page content and generate final response.
        """
        model = self.provider.get_llm()
        
        # 1. Gather structures for all indexed docs
        global_structure = {}
        for fname, doc_id in self.doc_registry.items():
            try:
                struct = self.client.get_document_structure(doc_id)
                global_structure[fname] = struct
            except:
                continue

        # 2. LLM Navigation
        navigation_prompt = f"""
        You are a Document Navigator. Based on the Document Structures provided, 
        identify the specific Document names and Page Numbers that likely contain 
        the answer to the user's question.
        Return ONLY a JSON list: [{"doc": "filename.txt", "pages": "1,2"}]
        
        QUESTION: {prompt}
        
        DOCUMENT STRUCTURES:
        {json.dumps(global_structure, indent=2)}
        
        JSON SELECTION:"""

        navigation_log = []
        retrieved_chunks = []
        sources = []

        try:
            res = model.generate_content(navigation_prompt).text.strip()
            if res.startswith("```json"): res = res[7:-3].strip()
            elif res.startswith("```"): res = res[3:-3].strip()
            
            selections = json.loads(res)
            navigation_log = selections
            
            # 3. Retrieve Page Content
            for sel in selections:
                fname = sel.get("doc")
                pages = sel.get("pages") # PageIndex uses string format like "1,2"
                
                if fname in self.doc_registry:
                    doc_id = self.doc_registry[fname]
                    content = self.client.get_page_content(doc_id, pages)
                    retrieved_chunks.append(f"[{fname} - Pages {pages}]:\n{content}")
                    sources.append(f"{fname} (Pages {pages})")
                    
        except Exception as e:
            print(f"  ! PageIndex reasoning error: {e}")

        # 4. Final Answer
        context = "\n\n".join(retrieved_chunks) if retrieved_chunks else "No relevant pages found in PageIndex."
        system_prompt = f"""
        You are a Vectorless RAG system. Answer the question using the following PageIndex retrieved content.
        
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
            metadata={
                "navigation": navigation_log,
                "is_vectorless": True,
                "pages_scanned": len(retrieved_chunks),
                "using_library": "VectifyAI/PageIndex"
            }
        )
