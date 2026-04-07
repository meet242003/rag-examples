import os
from src.engines.naive_rag import NaiveRAG
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from pathlib import Path

console = Console()

def run_naive_demo():
    # 1. SETUP
    console.print(Panel.fit("RAG ARCHITECTURE DEMO: [bold green]NAIVE RAG[/bold green]\n[italic]Built from scratch with Gemini & ChromaDB[/italic]", border_style="cyan"))
    
    engine = NaiveRAG()
    
    # 2. INGESTION (Checking for data)
    data_path = Path("./data/sample.txt")
    if not data_path.exists():
        console.print("[yellow]No sample data found. Creating a quick sample file...[/yellow]")
        data_path.parent.mkdir(parents=True, exist_ok=True)
        with open(data_path, "w", encoding="utf-8") as f:
            f.write("""
The architecture of a Retrieval-Augmented Generation (RAG) system consists of four main stages.
First, the ingestion stage where documents are loaded, cleaned, and split into smaller chunks.
Second, the indexing stage where each chunk is converted into a vector embedding and stored in a vector database like ChromaDB.
Third, the retrieval stage where a user query is also vectorized to find the most relevant chunks using similarity search.
Finally, the generation stage where the retrieved chunks are added to the prompt as context, and a Large Language Model (like Gemini) generates a final answer based only on that context.
Naive RAG is the simplest form and relies on a direct retrieve-then-generate pipeline without complex reasoning or re-ranking.
            """)
            
    engine.ingest("./data")
    
    # 3. QUERY LOOP
    while True:
        console.print("\n[bold yellow]Ready for your question! (type 'exit' to quit)[/bold yellow]")
        user_query = console.input("> ")
        
        if user_query.lower() in ['exit', 'quit']:
            break
            
        with console.status("[bold green]Processing RAG pipeline...") as status:
            response = engine.query(user_query)
            
        # Display results with clear separation
        console.print(Panel(Markdown(response.answer), title="[bold green]Gemini Response[/bold green]", border_style="green"))
        
        with console.expander("Show Retrieved Sources"):
            for i, src in enumerate(response.sources):
                console.print(f"- [dim]{src}[/dim]")

if __name__ == "__main__":
    run_naive_demo()
