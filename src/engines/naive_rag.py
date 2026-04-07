import os
from typing import List, Dict, Any
from pathlib import Path

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import Provider

class NaiveRAG(BaseRAG):
    """
    Standard Naive RAG approach implemented "from scratch".
    No hidden abstractions—only raw SDK calls.
    1. INGESTION: Load -> Simple Chunking -> Embedding APIs -> ChromaDB
    2. RETRIEVAL: Query Embedding -> Similarity Search -> Concatenate
    3. GENERATION: Prompt Construction -> Gemini Response
    """
    
    def __init__(self, collection_name: str = "naive_rag_from_scratch"):
        self.provider = Provider()
        self.collection = self.provider.get_collection(collection_name)
        self.chunk_size = 512
        self.chunk_overlap = 50

    @property
    def name(self) -> str:
        return "Naive RAG (Manual Pipeline)"

    def _chunk_text(self, text: str) -> List[str]:
        """
        Simple sliding window chunker.
        Visualizes exactly how text is split into pieces.
        """
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
        return chunks

    def ingest(self, file_path_or_dir: str):
        """
        Processes and adds documents to ChromaDB manually.
        """
        path = Path(file_path_or_dir)
        all_texts = []
        
        # 1. Load files (Recursive glob)
        if path.is_file():
            files = [path]
        else:
            files = list(path.rglob("*.txt")) or list(path.rglob("*.md"))
            
        print(f"\n[INGESTION] Step 1: Loading {len(files)} files...")
        
        doc_count = 0
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                # 2. Chunking
                chunks = self._chunk_text(content)
                for i, chunk in enumerate(chunks):
                    # 3. Preparation for Chroma (Docs + IDs + Metadatas)
                    all_texts.append({
                        "content": chunk,
                        "metadata": {"source": str(f), "chunk_idx": i},
                        "id": f"{f.name}_{i}_{doc_count}"
                    })
                    doc_count += 1
                    
        # 4. Embed & Store
        # We process in batches to avoid API rate limits/errors for too many embeddings
        print(f"[INGESTION] Step 2: Vectorizing {len(all_texts)} chunks...")
        batch_size = 50
        for i in range(0, len(all_texts), batch_size):
            batch = all_texts[i:i+batch_size]
            batch_contents = [b["content"] for b in batch]
            batch_ids = [b["id"] for b in batch]
            batch_metadatas = [b["metadata"] for b in batch]
            
            # --- THE MAGIC STEP ---
            # Manually get embeddings from Google
            embeddings = self.provider.get_embeddings(batch_contents)
            
            # Manually add to ChromaDB
            self.collection.add(
                documents=batch_contents,
                embeddings=embeddings,
                metadatas=batch_metadatas,
                ids=batch_ids
            )
            print(f"  > Progress: {i + len(batch)} / {len(all_texts)} chunks indexed.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Handles the complete RAG loop manually.
        Includes an optional Query Rewriting step for Conversational Memory.
        """
        search_query = prompt
        
        # 0. QUERY REWRITING (CONVERSATIONAL MEMORY)
        # We always rewrite if history exists to maintain a solid search query context.
        if history and len(history) > 0:
            print("\n[MEMORY] Step 0: Rewriting query based on conversation history...")
            history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history[-3:]]) # last 3 turns
            rewrite_prompt = f"""
Given the following conversation history and a follow-up question, rewrite the follow-up question to be a standalone search query.
If the follow-up question is already standalone, return it as is. Do not include any extra text.

HISTORY:
{history_str}

FOLLOW-UP QUESTION: {prompt}

STANDALONE SEARCH QUERY:"""
            model = self.provider.get_llm()
            # If rewrite fails or returns empty, fallback to the original prompt
            try:
                rewrite_res = model.generate_content(rewrite_prompt).text.strip()
                if rewrite_res:
                    search_query = rewrite_res
                    print(f"  > Rewritten for Search: '{search_query}'")
            except Exception as e:
                print(f"  > Rewriting failed, using original: {e}")

        # 1. EMBED THE QUERY
        print("\n[RETRIEVAL] Step 1: Vectorizing search query...")
        query_vector = self.provider.get_query_embedding(search_query)
        
        # 2. SEARCH CHROMADB
        print("[RETRIEVAL] Step 2: Searching for top results similarity search...")
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=5,
        )
        
        # 3. BUILD CONTEXT (WITH IDS FOR CITATIONS)
        # We explicitly prefix each chunk with an ID so the LLM can cite it
        retrieved_docs = results['documents'][0]
        context_str = ""
        for i, doc in enumerate(retrieved_docs):
            context_str += f"[ID: {i+1}]\n{doc}\n---\n"
            
        source_details = [m["source"] for m in results['metadatas'][0]]
        
        print(f"[RETRIEVAL] Step 3: Success! Found {len(retrieved_docs)} pieces for context.")
        
        # 4. AUGMENTED GENERATION (STREAMING + CITATION)
        print("[GENERATION] Step 4: Constructing prompt and preparing streaming response...")
        
        system_prompt = f"""
You are a helpful assistant. Use the provided context below to answer the user's question accurately.
EACH PIECE of context has an [ID: X]. Whenever you use a piece of information, 
you MUST cite it at the end of the sentence like [1], [2], etc. 

If you use multiple pieces, cite them all like [1][2].
If the answer is not in the context, say you don't know. 

CONTEXT:
{context_str}

USER QUESTION:
{prompt}

RESPONSE (include citations):
"""
        model = self.provider.get_llm()
        chat = model.start_chat(history=[{"role": m["role"].replace("assistant", "model"), "parts": [m["content"]]} for m in history] if history else None)
        
        # We start the stream
        response_stream = chat.send_message(system_prompt, stream=True)
        
        # Create a generator that yields text chunks
        def generate():
            for chunk in response_stream:
                yield chunk.text

        return RAGResponse(
            answer=generate(), # Passing the generator
            sources=source_details,
            retrieved_chunks=retrieved_docs,
            metadata={
                "retrieval_count": len(retrieved_docs),
                "rewritten_query": search_query if search_query != prompt else None
            }
        )


