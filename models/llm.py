from langchain_openai import ChatOpenAI  # <-- THE FIX: Import from langchain_openai
from langchain_google_genai import ChatGoogleGenerativeAI
import streamlit as st

def get_llm_provider(provider_name: str, api_key: str, model_name: str = None):
    """
    Initializes and returns the specified LLM provider instance.
    """
    try:
        if provider_name == "OpenRouter (Llama 4)":
            model = model_name or "meta-llama/llama-4-maverick:free"
            
            # This is the correct way to use OpenRouter with LangChain:
            return ChatOpenAI(
                model=model,
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1", # <-- Point to OpenRouter
                temperature=0.2
            )
            
        if provider_name == "Google Gemini":
            model = model_name or "gemini-2.5-flash-lite"
            return ChatGoogleGenerativeAI(
                google_api_key=api_key,
                model=model,
                temperature=0.2,
                convert_system_message_to_human=True
            )
            
    except Exception as e:
        st.error(f"Error initializing LLM provider {provider_name}: {e}")
        return None