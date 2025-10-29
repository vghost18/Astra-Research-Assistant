import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from models.embeddings import get_embedding_model # <-- Simplified import
import tempfile
import os

@st.cache_resource(show_spinner="Processing documents...")
def process_uploaded_files(_uploaded_files): # <-- No API key needed
    """
    Processes uploaded PDF files, splits them, creates embeddings
    using a free, local Hugging Face model.
    """
    try:
        all_docs = []
        for uploaded_file in _uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                tmp_file.write(uploaded_file.getvalue())
                tmp_file_path = tmp_file.name

            try:
                loader = PyPDFLoader(tmp_file_path)
                docs = loader.load()
                all_docs.extend(docs)
            except Exception as e:
                st.error(f"Error loading {uploaded_file.name}: {e}")
            finally:
                os.remove(tmp_file_path)

        if not all_docs:
            st.warning("No documents were successfully processed.")
            return None

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
        chunks = text_splitter.split_documents(all_docs)
        if not chunks:
            st.warning("Could not split documents into chunks.")
            return None

        # Simplified, robust logic:
        st.info("Using free HuggingFace embeddings (runs locally on your CPU).")
        embedding_model = get_embedding_model()
        
        if embedding_model is None:
            st.error("Could not load local embedding model.")
            return None

        vector_store = FAISS.from_documents(chunks, embedding_model)
        return vector_store.as_retriever()

    except Exception as e:
        st.error(f"Error processing RAG documents: {e}")
        return None