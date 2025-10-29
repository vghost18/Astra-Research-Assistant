import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings

@st.cache_resource # Add caching for speed
def get_embedding_model():
    """
    Initializes and returns a free local embedding model.
    Uses SentenceTransformers all-MiniLM-L6-v2.
    """
    try:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'} # Explicitly use CPU
        )
    except Exception as e:
        st.error(f"Error initializing embedding model: {e}")
        return None