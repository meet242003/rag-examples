import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse, BaseRetrievalModule
from ..retrievers.vector_retriever import VectorRetriever
from ..core.provider import provider

class MultimodalRAG(BaseRAG):
    """
    Multimodal RAG (Vision + Text).
    Handles documents that contain charts, diagrams, or images.
    
    1. During Ingestion: Use a Vision model (VLM) for 'Visual Captioning' of images/charts.
    2. During Search: Retrieve based on both text-similarity and visual-caption similarity.
    3. During Generation: Prompt can include extracted visual descriptions.
    """
    
    def __init__(self, collection_name: str = "multimodal_storage"):
        self.provider = provider
        self.collection = self.provider.get_collection(collection_name)
        self.retriever = VectorRetriever()
        
    @property
    def name(self) -> str:
        return "Multimodal (Vision-Language) RAG"

    def _caption_image_simulated(self, filename: str) -> str:
        """
        In a real app, this would use a VLM (Gemini 1.5 Vision) to describe the image.
        For this educational demo, we produce a caption based on filenames 
        of common charts/diagrams found in enterprise docs.
        """
        # Simulated responses for demo purposes
        if "revenue" in filename.lower():
            return f"DESCRIPTION: A bar chart showing revenue growth from 2021-2024. Q3 2023 shows a significant dip of 15% due to macro factors."
        elif "policy" in filename.lower():
            return f"DESCRIPTION: An organizational flow diagram showing the approval process for leave requests."
        else:
            return f"DESCRIPTION: A figure or diagram from {filename} illustrating technical concepts or data."

    def ingest(self, file_path_or_dir: str):
        """Standard text ingestion + image processing logic."""
        path = Path(file_path_or_dir)
        # Search for .txt (text) and imagine .png/.jpg files in the same directory
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        all_docs = []
        for f in files:
            # 1. Standard text chunks
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                chunks = [content[i:i+1000] for i in range(0, len(content), 800)]
                for idx, chunk in enumerate(chunks):
                    all_docs.append({
                        "id": f"{f.name}_T{idx}",
                        "content": chunk,
                        "metadata": {"source": str(f), "type": "text"}
                    })
            
            # 2. Simulated Multimodal Extraction (Charts/Images)
            # We assume for every text file, there's a related 'revenue_chart.png' for the demo
            images = [f"revenue_chart_for_{f.name}.png", f"approval_workflow_for_{f.name}.jpg"]
            print(f"  > [Multimodal] Processing simulated images for {f.name}...")
            for img_idx, img_name in enumerate(images):
                visual_caption = self._caption_image_simulated(img_name)
                all_docs.append({
                    "id": f"{f.name}_V{img_idx}",
                    "content": visual_caption, # We store the caption in the text search space
                    "metadata": {"source": img_name, "type": "visual"}
                })
        
        # Store
        contents = [b["content"] for b in all_docs]
        ids = [b["id"] for b in all_docs]
        metadatas = [b["metadata"] for b in all_docs]
        embeddings = self.provider.get_embeddings(contents)
        self.collection.add(documents=contents, embeddings=embeddings, metadatas=metadatas, ids=ids)
        print(f"  > [Multimodal] Ingested {len(all_docs)} multimodal components.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """Retrieval and generation with a preference for visual context if relevant."""
        results = self.retriever.execute([prompt], self.collection, limit=5)
        
        context = ""
        types_retrieved = []
        for r in results:
            t = r['metadata'].get('type', 'text')
            types_retrieved.append(t)
            context += f"[TYPE: {t.upper()}] Content: {r['content']}\n---\n"

        system_prompt = f"""
        You are a Multimodal RAG Assistant. 
        You have retrieved both text chunks AND visual descriptions of images/charts.
        Prioritize visual information if the user asks about charts, figures, or trends.
        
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
            metadata={"multimodal_types": types_retrieved}
        )
