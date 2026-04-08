import streamlit as st
import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

from src.engines.naive_rag import NaiveRAG
from src.engines.modular_rag import ModularRAG
from src.engines.agentic_rag import AgenticRAG
from src.engines.graph_rag import GraphRAG
from src.engines.vectorless_rag import VectorlessRAG
from src.engines.raptor_rag import RAPTOR
from src.engines.multimodal_rag import MultimodalRAG
from src.optimizers.query_rewriter import QueryRewriter
from src.optimizers.multi_query import MultiQueryExpansion
from src.optimizers.hyde import HyDEModule
from src.optimizers.decomposer import QueryDecomposer
from src.optimizers.router import AdaptiveRouter
from src.optimizers.corrective import CorrectiveRAG
from src.optimizers.reranker import LLMReranker
from src.optimizers.parent_expander import ParentDocumentExpander
from src.retrievers.vector_retriever import VectorRetriever
from src.retrievers.hybrid_retriever import HybridRetriever
from src.core.provider import provider

load_dotenv()

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="RAG Architectures from Scratch",
    page_icon="🤖",
    layout="wide"
)

st.title("🏗️ RAG Architectures: [bold green]From Scratch[/bold green]")
st.markdown("""
Build, visualize, and understand the moving parts of different RAG systems. 
No high-level frameworks—just raw SDKs (Gemini & ChromaDB).
""")

# --- INITIALIZE STATE ---
if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = NaiveRAG()

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# --- SIDEBAR: CONTROLS & INGESTION ---
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # Engine Selection
    engine_type = st.selectbox(
        "Choose RAG Engine",
        ["Naive RAG (Manual)", "Modular RAG (Optimized)", "Autonomous Agentic RAG", "Graph-Enhanced RAG", "Vectorless (ToC) RAG", "RAPTOR (Tree-Summaries)", "Multimodal (Visual) RAG"],
        index=0
    )
    
    st.divider()
    
    # ADVANCED OPTIONS (for Modular RAG)
    active_pre = []
    active_post = []
    
    if engine_type == "Modular RAG (Optimized)":
        st.header("🛠️ Optimizations")
        
        # 1. Pre-Retrieval
        st.subheader("1. Pre-Retrieval")
        if st.checkbox("Context-Aware Query Rewriting", value=True, help="Use conversation history to improve query."):
            active_pre.append(QueryRewriter())
        if st.checkbox("Multi-Query Expansion", value=False, help="Generate search query variations."):
            active_pre.append(MultiQueryExpansion())
        if st.checkbox("HyDE (Hypothetical Doc)", value=False, help="Generate a hypothetical answer to improve semantic matching."):
            active_pre.append(HyDEModule())
        if st.checkbox("Query Decomposition (Branch)", value=False, help="Split complex queries into sub-parts."):
            active_pre.append(QueryDecomposer())
        if st.checkbox("Adaptive Query Router", value=False, help="Classify query complexity (Direct, Simple, Complex)."):
            active_pre.append(AdaptiveRouter())
            
        # 1.5 Retrieval (Core Engine)
        st.subheader("1.5 Retrieval Engine")
        retriever_type = st.radio(
            "Search Method",
            ["Vector Only", "Hybrid (Vector + Keyword)"],
            index=0,
            horizontal=True
        )
        selected_retriever = HybridRetriever() if retriever_type == "Hybrid (Vector + Keyword)" else VectorRetriever()

        # 2. Post-Retrieval
        st.subheader("2. Post-Retrieval")
        if st.checkbox("LLM Re-ranking", value=False, help="Re-sort chunks by relevance using a smarter look."):
            active_post.append(LLMReranker())
        
        if st.checkbox("Corrective Evaluation (CRAG)", value=False, help="Filter out irrelevant chunks using a judge model."):
            active_post.append(CorrectiveRAG())

        if st.checkbox("Self-Reflection (Self-RAG)", value=False, help="Emit reflection tokens like [IsRel], [IsSup] during answer generation."):
            self_reflection = True
        else:
            self_reflection = False

        if st.checkbox("Parent-Document Expansion", value=False, help="Swap small snippets for their full parent context."):
            active_post.append(ParentDocumentExpander())
            
        # 3. Ingestion Settings
        st.subheader("3. Ingestion (Storage)")
        use_contextual = st.checkbox("Contextual Ingestion (Anthropic)", value=False, help="Add document-level context to every chunk (Slower Ingest).")

        # Dynamically set the engine
        st.session_state.rag_engine = ModularRAG(
            pre_modules=active_pre,
            retriever=selected_retriever,
            post_modules=active_post,
            enable_contextual_ingest=use_contextual,
            enable_self_reflection=self_reflection
        )
    elif engine_type == "Autonomous Agentic RAG":
        st.session_state.rag_engine = AgenticRAG()
    elif engine_type == "Graph-Enhanced RAG":
        st.session_state.rag_engine = GraphRAG()
    elif engine_type == "Vectorless (ToC) RAG":
        st.session_state.rag_engine = VectorlessRAG()
    elif engine_type == "RAPTOR (Tree-Summaries)":
        st.session_state.rag_engine = RAPTOR()
    elif engine_type == "Multimodal (Visual) RAG":
        st.session_state.rag_engine = MultimodalRAG()
    else:
        # Fallback to Naive
        st.session_state.rag_engine = NaiveRAG()
    
    st.divider()
    
    st.header("📂 Data Ingestion")
    uploaded_files = st.file_uploader("Upload .txt or .md files", accept_multiple_files=True)
    
    if st.button("🔥 Ingest Documents", use_container_width=True):
        if uploaded_files:
            # Create a localized temporary folder for ingestion 
            with tempfile.TemporaryDirectory() as tmp_dir:
                for uploaded_file in uploaded_files:
                    file_path = Path(tmp_dir) / uploaded_file.name
                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                
                with st.spinner("Chunking & Vectorizing..."):
                    st.session_state.rag_engine.ingest(tmp_dir)
                st.success(f"Successfully indexed {len(uploaded_files)} files!")
        else:
            st.warning("Please upload at least one file.")

    st.divider()
    if st.button("🗑️ Clear Chat History", type="secondary"):
        st.session_state.chat_history = []
        st.rerun()

# --- MAIN AREA: THE RAG INTERFACE ---
col1, col2 = st.columns([1, 1], gap="large")

# Left Column: Chat Interaction
with col1:
    st.subheader("💬 Chat with your Data")
    
    # Display Chat History
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Chat Input
    query = st.chat_input("Ask a question about your documents...")
    
    if query:
        # Add User Message
        st.session_state.chat_history.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.write(query)
            
        # Process RAG
        with st.chat_message("assistant"):
            with st.spinner("Retrieving..."):
                # Pass history always
                history_data = st.session_state.chat_history[:-1]
                response = st.session_state.rag_engine.query(query, history=history_data)
            
            # Streaming Generation
            # We use st.write_stream which handles the generator directly
            full_response = st.write_stream(response.answer)
            
            # Add Assistant Message to history ONLY after completion
            st.session_state.chat_history.append({
                "role": "assistant", 
                "content": full_response, 
                "trace": response
            })

# Right Column: Visualization (The "Moving Parts")
with col2:
    st.subheader("🔍 RAG TRACE: [italic]Behind the Scenes[/italic]")
    
    if st.session_state.chat_history:
        last_item = st.session_state.chat_history[-1]
        
        # We only show trace for assistant messages
        if last_item["role"] == "assistant" and "trace" in last_item:
            trace = last_item["trace"]
            
            # Step 0: Engine Specific Trace
            if trace.metadata.get("is_agentic") and trace.metadata.get("agent_trace"):
                st.markdown("#### 🕵️ Agent Research Steps")
                for i, step in enumerate(trace.metadata["agent_trace"]):
                    with st.expander(f"Step {i+1}: {step['tool']}"):
                        st.write(f"**Input:** {step['input']}")
                        st.info(f"**Action Result:** {step['output']}")

            if trace.metadata.get("extracted_entities"):
                st.markdown("#### 🕸️ Graph Entities Found")
                st.write(f"Matched Nodes: **{', '.join(trace.metadata['matched_nodes'])}**")
                st.caption("Retrieval performed via Knowledge Graph traversal.")

            if trace.metadata.get("navigation"):
                st.markdown("#### 🗺️ PageIndex Navigation")
                st.write("The LLM navigated the PageIndex to find these specific pages:")
                st.json(trace.metadata["navigation"])
                st.info(f"Scanning {trace.metadata.get('pages_scanned', 0)} specific pages.")

            if trace.metadata.get("tree_levels_retrieved"):
                st.markdown("#### 🌲 RAPTOR Hierarchical Trace")
                st.write(f"Tree levels queried: **{trace.metadata['tree_levels_retrieved']}**")
                st.caption("Level > 0 = Abstract Summaries, Level 0 = Granular Details.")

            if trace.metadata.get("multimodal_types"):
                st.markdown("#### 🖼️ Multimodal Sources")
                st.info(f"Retrieved {trace.metadata.get('visual_count', 0)} visual elements and {trace.metadata.get('text_count', 0)} text snippets.")

            # Step 1: Query Rewriting (if enabled)
            if trace.metadata.get("rewritten_query"):
                st.markdown("#### 0. Context-Aware Query Rewriting")
                st.warning(f"Original: '{st.session_state.chat_history[-2]['content']}'")
                st.success(f"Rewritten for Search: **'{trace.metadata['rewritten_query']}'**")
                st.caption("This step allows the system to find the right vectors even when you use pronouns like 'he' or 'it'.")

            # Step 1: Retrieval Visualization
            st.markdown("#### 1. Retrieval (Search Phase)")
            
            # Show expansion if present
            if trace.metadata.get("search_queries_used"):
                st.write(f"Executed parallel search for **{len(trace.metadata['search_queries_used'])}** variations.")
                with st.expander("Show queries used"):
                    for q in trace.metadata['search_queries_used']:
                        st.code(q)
            
            st.info(f"Top-k chunks found in ChromaDB: {trace.metadata.get('retrieval_count', 0)}")
            
            # Show the actual chunks
            for i, chunk_text in enumerate(trace.retrieved_chunks):
                src_name = Path(trace.sources[i]).name if i < len(trace.sources) else "Unknown"
                with st.expander(f"[ID: {i+1}] Snippet from {src_name}"):
                    st.write(chunk_text)

            # Step 2: Augmentation (The Prompt)
            st.markdown("#### 2. Augmentation (Final Prompt sent to Gemini)")
            # We recreate a representation of the prompt
            st.code(f"""
SYSTEM: Use context to answer question.
CONTEXT: [...] {len(trace.retrieved_chunks)} snippets [...]
QUESTION: {st.session_state.chat_history[-2]['content']}
            """, language="markdown")
            
            # Step 3: Generation
            st.markdown("#### 3. Generation")
            st.success("✅ Gemini (1.5 Flash) generated answer successfully.")
    else:
        st.info("Ask a question to see the internal RAG trace visualization here.")

st.divider()
st.caption("Powered by Google Gemini 1.5 & ChromaDB")
