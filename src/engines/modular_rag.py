from ..optimizers.query_rewriter import QueryRewriter
from ..optimizers.multi_query import MultiQueryExpansion
from ..optimizers.hyde import HyDEModule
from ..optimizers.decomposer import QueryDecomposer
from ..optimizers.router import AdaptiveRouter
from ..optimizers.reranker import LLMReranker
from ..optimizers.parent_expander import ParentDocumentExpander

class ModularRAG(BaseRAG):
    """
    The advanced engine that handles the RAG pipeline by executing a 
    provided list of plug-and-play modules.
    
    1. PRE-RETRIEVAL (Expansion, Rewriting)
    2. RETRIEVAL (Vector + Metadata)
    3. POST-RETRIEVAL (Re-ranking, Context Expansion)
    4. GENERATION (Augmented Streaming)
    """
    
    def __init__(self, 
                 collection_name: str = "modular_rag_storage",
                 pre_modules: List[BasePreRetrievalModule] = None,
                 retriever: BaseRetrievalModule = None,
                 post_modules: List[BasePostRetrievalModule] = None,
                 enable_contextual_ingest: bool = False,
                 enable_self_reflection: bool = False):
        self.provider = provider
        self.collection = self.provider.get_collection(collection_name)
        
        # Modules injected from the UI
        self.pre_modules = pre_modules or []
        self.retriever = retriever or VectorRetriever()
        self.post_modules = post_modules or []
        
        # Settings
        self.enable_contextual_ingest = enable_contextual_ingest
        self.enable_self_reflection = enable_self_reflection
        self.chunk_size = 512
        self.chunk_overlap = 50

    @property
    def name(self) -> str:
        return "Advanced Modular RAG"

    def _chunk_text(self, text: str, size: int, overlap: int) -> List[str]:
        words = text.split()
        chunks = []
        for i in range(0, len(words), size - overlap):
            chunk = " ".join(words[i:i + size])
            chunks.append(chunk)
        return chunks

    def ingest(self, file_path_or_dir: str):
        """
        Creates a dual-layer store for Parent-Document retrieval.
        Parents (2000 words) -> Context for LLM
        Children (500 words) -> Vectors for similarity search
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        parent_store = self.provider.get_parents_collection()
        
        child_docs = []
        parent_docs = []
        
        doc_count = 0
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                # 1. Create Parents (The Big Picture)
                parents = self._chunk_text(content, size=2000, overlap=200)
                
                # Contextual Ingestion: Get a high-level summary of the whole file
                file_context = ""
                if self.enable_contextual_ingest:
                    print(f"  > Generating document-level context for {f.name}...")
                    model = self.provider.get_llm()
                    summary_prompt = f"Summarize the main purpose and content of the following document in 2-3 sentences. Do not be overly detailed.\n\nDOCUMENT:\n{content[:5000]}" # first 5k chars
                    try:
                        file_context = model.generate_content(summary_prompt).text.strip()
                    except:
                        file_context = f"A document titled {f.name}"

                for p_idx, p_content in enumerate(parents):
                    parent_id = f"{f.name}_p{p_idx}_{doc_count}"
                    parent_docs.append({
                        "id": parent_id,
                        "content": p_content,
                        "metadata": {"source": str(f)}
                    })
                    
                    # 2. Create Children for THIS Parent (The Search Keys)
                    children = self._chunk_text(p_content, size=512, overlap=50)
                    for c_idx, c_content in enumerate(children):
                        child_content = c_content
                        # Apply Contextual Chunk Headers (Anthropic style)
                        if self.enable_contextual_ingest:
                             child_content = f"CONTEXT: {file_context}\n\nSNIPPET: {c_content}"

                        child_docs.append({
                            "id": f"{parent_id}_c{c_idx}",
                            "content": child_content,
                            "metadata": {
                                "source": str(f), 
                                "parent_id": parent_id, 
                                "child_idx": c_idx
                            }
                        })
                doc_count += 1
                    
        # 3. Store Parents (No embeddings needed, just a key-value store)
        print(f"[INGESTION] Saving {len(parent_docs)} Parent documents...")
        parent_store.upsert(
            ids=[p["id"] for p in parent_docs],
            documents=[p["content"] for p in parent_docs],
            metadatas=[p["metadata"] for p in parent_docs]
        )

        # 4. Store Children (Embed & Store)
        print(f"[INGESTION] Embedding {len(child_docs)} Child chunks for vector search...")
        batch_size = 50
        for i in range(0, len(child_docs), batch_size):
            batch = child_docs[i:i+batch_size]
            contents = [b["content"] for b in batch]
            ids = [b["id"] for b in batch]
            metadatas = [b["metadata"] for b in batch]
            
            embeddings = self.provider.get_embeddings(contents)
            self.collection.add(
                documents=contents, 
                embeddings=embeddings, 
                metadatas=metadatas, 
                ids=ids
            )
        print("  > Success! Ingestion complete.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Run the complete pipeline through every active module.
        """
        # PHASE 1: PRE-RETRIEVAL (Transforming the Input)
        search_queries = [prompt]
        trace_data = {}
        
        print("\n--- PHASE 1: PRE-RETRIEVAL ---")
        for module in self.pre_modules:
            print(f"[Module: {module.name}] Running...")
            # Each module can look at the original prompt or history
            # For simplicity, we apply them sequentially to the 'primary' query
            # (In a more advanced setup, we might parallelize)
            results = module.execute(search_queries[0], history)
            search_queries = list(set(search_queries + results)) # Union
        
        trace_data["final_search_queries"] = search_queries
        print(f"  > Executing retrieval for {len(search_queries)} queries using {self.retriever.name}.")

        # PHASE 2: RETRIEVAL (The Look-up Phase)
        print("\n--- PHASE 2: RETRIEVAL ---")
        # Every retriever handles its own logic (Vector, Hybrid, etc.)
        all_retrieved_results = self.retriever.execute(
            queries=search_queries, 
            collection=self.collection, 
            limit=10 if self.post_modules else 5
        )
        
        all_retrieved_contents = [r["content"] for r in all_retrieved_results]
        all_retrieved_metadatas = [r["metadata"] for r in all_retrieved_results]
        
        print(f"  > Found {len(all_retrieved_contents)} total raw results.")

        # PHASE 3: POST-RETRIEVAL (The 'Filter' stage)
        print("\n--- PHASE 3: POST-RETRIEVAL ---")
        final_results = [
            {"content": c, "metadata": m} 
            for c, m in zip(all_retrieved_contents, all_retrieved_metadatas)
        ]
        
        for module in self.post_modules:
            print(f"[Module: {module.name}] Running...")
            # Post-modules usually need the original query to judge relevance
            # We filter/re-rank the current set of results
            current_contents = [r["content"] for r in final_results]
            current_metas = [r["metadata"] for r in final_results]
            
            final_results = module.execute(prompt, current_contents, current_metas)
            
        print(f"  > Final count for context: {len(final_results)}")

        # PHASE 4: GENERATION
        print("\n--- PHASE 4: GENERATION ---")
        context_str = ""
        for i, res in enumerate(final_results):
            context_str += f"[ID: {i+1}]\n{res['content']}\n---\n"

        system_prompt = f"""
You are a context-enhanced AI assistant. Use the provided context to answer the question.
Citations: You MUST cite every source used with [1], [2], etc.
If the answer is NOT in the context, be honest and say so.

CONTEXT:
{context_str}

USER QUESTION:
{prompt}
"""

        if self.enable_self_reflection:
            system_prompt += """
Show your internal self-reflection tokens during generation:
- Use [IsRel: Relevant/Irrelevant] to judge the context quality.
- Use [IsSup: Yes/No/Partial] to judge if your answer is supported by the context.
- Use [IsUse: Yes/No] to judge the final usefulness.

RESPONSE:"""
        else:
            system_prompt += "\nRESPONSE:"
        
        model = self.provider.get_llm()
        chat = model.start_chat(history=[{"role": m["role"].replace("assistant", "model"), "parts": [m["content"]]} for m in history] if history else None)
        response_stream = chat.send_message(system_prompt, stream=True)
        
        def generate():
            for chunk in response_stream:
                yield chunk.text

        return RAGResponse(
            answer=generate(),
            sources=[r["metadata"]["source"] for r in final_results],
            retrieved_chunks=[r["content"] for r in final_results],
            metadata={
                "retrieval_count": len(final_results),
                "search_queries_used": search_queries,
                "trace": trace_data # Any internal data from modules
            }
        )
