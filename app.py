# app.py
import streamlit as st
from ingest import ingest_file
from search import answer_query
import os
from dotenv import load_dotenv
import chromadb

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CHROMA_DIR = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME = "legal_docs"

# Configure Streamlit page
st.set_page_config(page_title="Inscribe.AI", layout="centered")
st.title("Inscribe.AI")

# Simple password gate (for dev only)
if "authorized" not in st.session_state:
    st.session_state.authorized = False

if not st.session_state.authorized:
    pwd = st.text_input("Enter password to access (for dev only)", type="password")
    if st.button("Enter"):
        if pwd == "devpass":  # change to something secure
            st.session_state.authorized = True
        else:
            st.error("Wrong password")
    st.stop()

# ---------------- File Upload ----------------
st.header("Upload files")
uploaded_files = st.file_uploader("PDF / DOCX / TXT", accept_multiple_files=True)
uploader_name = st.text_input("Uploader name (optional)")

agree = st.checkbox("I agree to giving consent to Inscribe.AI to process my documents")

if agree:
    st.success("Consent confirmed. Ready to upload and process documents.")
else:
    st.warning("You must agree before uploading")

if st.button("Ingest files"):
    if not uploaded_files:
        st.warning("Please choose files")
    else:
        status_area = st.empty()
        for f in uploaded_files:
            if agree:
                b = f.read()
                status_area.text(f"Ingesting {f.name}...")
                res = ingest_file(f.name, b, uploader=uploader_name or "unknown")
                status_area.text(f"Ingested {res['file']}: {res['added']} chunks")
            else:
                st.error("You must agree to the consent checkbox to upload")
        st.success("Done ingesting")

# ---------------- Clear Database ----------------
st.header("Manage Database")
if st.button("Clear all documents from the database"):
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        st.text("Clearing collection...")
        client.delete_collection(COLLECTION_NAME)
    st.success("Database cleared! You can now upload new documents.")

# ---------------- Query Section ----------------
st.header("Query")
q = st.text_area("Ask a question about your ingested documents")

if st.button("Search"):
    if not q:
        st.warning("Type a question")
    else:
        if not GROQ_API_KEY:
            st.error("Set GROQ_API_KEY in .env to run retrieval + LLM")
        else:
            with st.spinner("Searching..."):
                res = answer_query(q)

            if isinstance(res, dict) and "result" in res:
                st.markdown("### Answer")
                st.write(res["result"])

                if res.get("sources"):
                    with st.expander("📚 Referenced Sources & Pages", expanded=True):
                        for s in res["sources"]:
                            st.markdown(f"- **{s['source']}** — Page {s['page']}")

                metrics = res.get("metrics") or {}
                if metrics.get("total_sec") is not None:
                    with st.expander("📊 Query Latency & Token Telemetry", expanded=False):
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("Retrieval", f"{metrics.get('retrieval_sec', 0):.2f}s")
                        c2.metric("Generation", f"{metrics.get('generation_sec', 0):.2f}s")
                        c3.metric("Tokens", f"{metrics.get('total_tokens', 0)}")
                        c4.metric("Est. Cost", f"${metrics.get('estimated_cost_usd', 0):.6f}")
            else:
                st.write(res)

tab1, tab2 = st.sidebar.tabs(["About Us", "Contact Us"])

with tab1:
    st.write("""
    # About Inscribe.AI
    Inscribe.AI is a demo application that allows users to upload legal documents and query them using natural language. 
    It leverages Groq's LLM capabilities and ChromaDB for vector storage.
    
    ## Features
    - Upload multiple documents (PDF, DOCX, TXT)
    - Ingest and process documents into vector embeddings
    - Query documents with natural language questions
    - Get structured answers with source citations
    """)

with tab2:
    st.write("📧 contact@inscribe.ai")
