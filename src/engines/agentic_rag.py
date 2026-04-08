import os
from typing import List, Dict, Any, Union, Generator
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

# LlamaIndex Imports
from llama_index.core import VectorStoreIndex, Document, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core.agent import ReActAgent
from llama_index.core.tools import QueryEngineTool, ToolMetadata, FunctionTool

class AgenticRAG(BaseRAG):
    """
    Autonomous Agentic RAG using LlamaIndex and Gemini.
    Uses ReAct (Reasoning + Acting) to decide when to search internal docs 
    or fallback to web search via Tavily.
    """
    
    def __init__(self, collection_name: str = "agentic_rag_llama"):
        self.provider = provider
        self.collection_name = collection_name
        self.chroma_collection = self.provider.get_collection(collection_name)
        self.vector_store = ChromaVectorStore(chroma_collection=self.chroma_collection)
        self.storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
        
        # We'll initialize the index only if it has documents
        self.index = None
        self._refresh_index()
        
    @property
    def name(self) -> str:
        return "Autonomous Agentic RAG (LlamaIndex)"

    def _refresh_index(self):
        """Initializes or refreshes the LlamaIndex from ChromaDB."""
        if self.chroma_collection.count() > 0:
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store, 
                storage_context=self.storage_context
            )

    def ingest(self, file_path_or_dir: str):
        """Ingests documents into the LlamaIndex."""
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        documents = []
        for f in files:
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                documents.append(Document(text=content, metadata={"source": f.name}))
        
        if documents:
            if self.index:
                for doc in documents:
                    self.index.insert(doc)
            else:
                self.index = VectorStoreIndex.from_documents(
                    documents, 
                    storage_context=self.storage_context
                )
        print(f"  > [AgenticRAG] Ingested {len(documents)} documents.")

    def web_search_tool(self, query: str) -> str:
        """Search the web for late-breaking information or general knowledge fallback."""
        print(f"    - Agent is searching the web: '{query}'")
        results = self.provider.get_tavily_search(query)
        context = ""
        for i, r in enumerate(results):
            context += f"[Web Result {i+1}]: {r['content']} (Source: {r['url']})\n"
        return context if context else "No web results found."

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        The Agentic Loop.
        1. Initialize ReAct Agent.
        2. Set up tools: Vector Query Engine + Web Search.
        3. Execute and capture trace.
        """
        if not self.index:
            self._refresh_index()

        # 1. Define Tools
        tools = [
            FunctionTool.from_defaults(
                fn=self.web_search_tool,
                name="web_search",
                description="Use this tool to search the internet for current events or information not found in internal documents."
            )
        ]

        if self.index:
            query_engine = self.index.as_query_engine(similarity_top_k=3)
            tools.append(
                QueryEngineTool(
                    query_engine=query_engine,
                    metadata=ToolMetadata(
                        name="internal_doc_search",
                        description="Search the user's uploaded documents for specific information."
                    )
                )
            )

        # 2. Initialize Agent
        agent = ReActAgent.from_tools(
            tools, 
            llm=self.provider.get_llama_llm(model_name="models/gemini-1.5-pro"),
            verbose=True
        )

        # 3. Execute
        response = agent.chat(prompt)
        
        # Capture trace from LlamaIndex agent (simplified for demo)
        # In a real app, we would use a callback manager to get precise steps
        trace_steps = []
        for source in response.sources:
            trace_steps.append({
                "tool": source.tool_name,
                "input": source.raw_input,
                "output": str(source.raw_output)[:500] + "..."
            })

        def generate_ans():
            yield response.response

        return RAGResponse(
            answer=generate_ans(),
            sources=[s.tool_name for s in response.sources] if response.sources else ["Agent Reasoning"],
            retrieved_chunks=[str(s.raw_output) for s in response.sources],
            metadata={
                "steps": len(response.sources),
                "is_agentic": True,
                "agent_trace": trace_steps
            }
        )
