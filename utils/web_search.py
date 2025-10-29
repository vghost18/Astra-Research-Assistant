from langchain_community.tools.tavily_search import TavilySearchResults
import streamlit as st

def get_web_search_tool(api_key: str):
    """
    Initializes and returns the Tavily web search tool.
    """
    if not api_key:
        st.warning("Tavily API key is not set. Web search will be disabled.")
        return None
    try:
        return TavilySearchResults(
            api_key=api_key,
            max_results=3,
            description="A search engine tool. Useful for when you need to answer questions about current events, "
                        "recent information, or topics not covered in the local knowledge base."
        )
    except Exception as e:
        st.error(f"Error initializing Tavily search tool: {e}")
        return None