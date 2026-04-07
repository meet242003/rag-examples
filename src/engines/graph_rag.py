import os
from typing import List, Dict, Any, Union
from pathlib import Path
import json

from ..core.base import BaseRAG, RAGResponse
from ..core.provider import provider

class GraphRAG(BaseRAG):
    """
    Graph RAG (Knowledge Graph Enhanced).
    Extracts entities and relationships from documents to build a KG.
    At query time, it performs 'entity-linked retrieval' to find 
    related concepts even if they aren't in the same chunk.
    """
    
    def __init__(self, collection_name: str = "graph_rag_entities"):
        self.provider = provider
        # We store the 'Graph' in a simple local JSON file for this demo
        self.graph_path = Path("graph_store.json")
        self.graph = self._load_graph()
        
    @property
    def name(self) -> str:
        return "Graph-Enhanced RAG"

    def _load_graph(self) -> Dict[str, List[Dict[str, str]]]:
        if self.graph_path.exists():
            with open(self.graph_path, "r") as f:
                return json.load(f)
        return {}

    def _save_graph(self):
        with open(self.graph_path, "w") as f:
            json.dump(self.graph, f, indent=2)

    def ingest(self, file_path_or_dir: str):
        """
        Extract triplets from documents using LLM.
        Triplet: (Subject) --[Relation]--> (Object)
        """
        path = Path(file_path_or_dir)
        files = list(path.rglob("*.txt")) or list(path.rglob("*.md")) if not path.is_file() else [path]
        
        model = self.provider.get_llm()
        
        for f in files:
            print(f"  > [GraphRAG] Extracting entities from {f.name}...")
            with open(f, "r", encoding="utf-8") as file:
                content = file.read()
                
                # We take the first 4000 chars for entity extraction in this demo
                prompt = f"""
                Extract the top 5 entities and their relationships from the following text.
                Return ONLY a JSON list of triplets: [["Entity1", "RELATION", "Entity2"], ...]
                
                TEXT:
                {content[:4000]}
                
                JSON TRIPLETS:"""
                
                try:
                    res = model.generate_content(prompt).text.strip()
                    if res.startswith("```json"): res = res[7:-3].strip()
                    elif res.startswith("```"): res = res[3:-3].strip()
                    
                    triplets = json.loads(res)
                    for sub, rel, obj in triplets:
                        if sub not in self.graph: self.graph[sub] = []
                        self.graph[sub].append({"rel": rel, "obj": obj, "source": f.name})
                except Exception as e:
                    print(f"    ! Error extracting from {f.name}: {e}")
        
        self._save_graph()
        print(f"  > Graph now has {len(self.graph)} unique entities.")

    def query(self, prompt: str, history: List[Dict[str, str]] = None) -> RAGResponse:
        """
        Step 1: Extract entities from user query.
        Step 2: Traverse graph to find related facts.
        Step 3: Generate answer using Graph Context.
        """
        model = self.provider.get_llm()
        
        # 1. Identify entities in prompt
        find_entities_prompt = f"Identify the 2 main entities mentioned in this question. Return as a comma-separated list.\n\nQUESTION: {prompt}\nENTITIES:"
        try:
            entities_str = model.generate_content(find_entities_prompt).text.strip()
            query_entities = [e.strip() for e in entities_str.split(",") if e.strip()]
        except:
            query_entities = []

        # 2. Retrieve Graph Context
        graph_context = ""
        found_nodes = []
        for entity in query_entities:
            # Simple fuzzy match / exact match
            if entity in self.graph:
                found_nodes.append(entity)
                graph_context += f"Information about {entity}:\n"
                for edge in self.graph[entity][:5]: # limit edges
                    graph_context += f"- {entity} is related to {edge['obj']} via '{edge['rel']}' (Source: {edge['source']})\n"

        # 3. Final Answer
        system_prompt = f"""
        You are a Graph-Enhanced RAG system. Use the following Knowledge Graph info to answer the question.
        
        KNOWLEDGE GRAPH CONTEXT:
        {graph_context if graph_context else "No graph relationships found for query entities."}
        
        QUESTION: {prompt}
        
        ANSWER:"""
        
        response_stream = model.generate_content(system_prompt, stream=True)
        
        def generate():
            for chunk in response_stream:
                yield chunk.text

        return RAGResponse(
            answer=generate(),
            sources=list(set([edge['source'] for node in found_nodes for edge in self.graph[node]] if found_nodes else [])),
            retrieved_chunks=[graph_context],
            metadata={"extracted_entities": query_entities, "matched_nodes": found_nodes}
        )
