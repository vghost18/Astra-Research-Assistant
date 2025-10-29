import os
from dotenv import load_dotenv

def load_api_keys():
    """
    Loads API keys from environment variables.
    """
    try:
        # Load environment variables from .env file
        load_dotenv()
        
        keys = {
            "openrouter": os.getenv("OPENROUTER_API_KEY"), # <-- ADD THIS
            "gemini": os.getenv("GEMINI_API_KEY"),
            "tavily": os.getenv("TAVILY_API_KEY")
            # "groq": os.getenv("GROQ_API_KEY"), # <-- REMOVED THIS
        }
        
        if not all(keys.values()):
            print("Warning: Not all API keys are set in the .env file.")
            
        return keys
    except Exception as e:
        print(f"Error loading API keys: {e}")
        return {}

# Load keys at import time
API_KEYS = load_api_keys()