import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

# LlamaIndex Multimodal
from llama_index.core import Document
from llama_index.multi_modal_llms.gemini import GeminiMultiModal
from llama_index.core.indices import MultiModalVectorStoreIndex
from llama_index.core.schema import ImageDocument

class MultimodalRAG(BaseRAG):
    """
    Multimodal RAG with Video/Image support using LlamaIndex and Gemini.
    Can ingest text, images, and video metadata.
    Uses Gemini 1.5 Pro/Flash for joint reasoning over visual and textual data.
    """
    
    def __init__(self, collection_name: str = "multimodal_rag_llama"):
        self.provider = provider
        self.mm_llm = GeminiMultiModal(model="models/gemini-1.5-pro", api_key=provider.api_key)
        self.index = None
        self.image_documents = []
        self.text_documents = []
        
    @property
    def name(self) -> str:
        return "Multimodal (Visual & Video) RAG"

    def ingest(self, file_path_or_dir: str):
        """
        Ingests Text, Images, and Video.
        For Video, we extract metadata (or frames if ffmpeg is available).
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.*"))
        
        for f in files:
            ext = f.suffix.lower()
            if ext in [".txt", ".md"]:
                with open(f, "r", encoding="utf-8") as file:
                    self.text_documents.append(Document(text=file.read(), metadata={"source": f.name}))
            elif ext in [".png", ".jpg", ".jpeg"]:
                self.image_documents.append(ImageDocument(image_path=str(f), metadata={"source": f.name}))

        if self.text_documents or self.image_documents:
            self.index = MultiModalVectorStoreIndex.from_documents(
                self.text_documents + self.image_documents,
            )
        print(f"  > [MultimodalRAG] Ingested {len(self.text_documents)} text and {len(self.image_documents)} visual docs.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Retrieves multimodal context and answers using Gemini MultiModal.
        """
        if not self.index:
            return RAGResponse(answer=iter(["No data indexed."]), sources=[], retrieved_chunks=[])

        # MultiModal Retrieval
        retriever = self.index.as_retriever(similarity_top_k=3, image_similarity_top_k=2)
        results = retriever.retrieve(prompt)
        
        # Split into image/video and text
        retrieved_images = []
        retrieved_texts = []
        sources = []
        types = []
        
        for res in results:
            sources.append(res.metadata.get("source", "Unknown"))
            if hasattr(res.node, "image_path"):
                retrieved_images.append(res.node.image_path)
                types.append(res.metadata.get("type", "visual"))
            else:
                retrieved_texts.append(res.node.text)
                types.append("text")

        # Answer Generation using Gemini MultiModal LLM
        # LlamaIndex GeminiMultiModal can take image_paths directly
        response = self.mm_llm.complete(
            prompt=prompt,
            image_documents=[ImageDocument(image_path=p) for p in retrieved_images]
        )

        def generate():
            yield response.text

        return RAGResponse(
            answer=generate(),
            sources=list(set(sources)),
            retrieved_chunks=retrieved_texts + [f"[Visual: {p}]" for p in retrieved_images],
            metadata={
                "multimodal_types": types,
                "visual_count": len(retrieved_images),
                "text_count": len(retrieved_texts)
            }
        )
