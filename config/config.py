import os
from dotenv import load_dotenv

def load_api_keys():
   
    try:
        load_dotenv()
        
        keys = {
            "openrouter": os.getenv("OPENROUTER_API_KEY"), 
            "gemini": os.getenv("GEMINI_API_KEY"),
            "tavily": os.getenv("TAVILY_API_KEY")
          
        }
        
        if not all(keys.values()):
            print("Warning: Not all API keys are set in the .env file.")
            
        return keys
    except Exception as e:
        print(f"Error loading API keys: {e}")
        return {}

API_KEYS = load_api_keys()