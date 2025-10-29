import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings

@st.cache_resource 
def get_embedding_model():
    
    try:
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'} 
        )
    except Exception as e:
        st.error(f"Error initializing embedding model: {e}")
        return None