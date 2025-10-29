import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain.tools.retriever import create_retriever_tool
from langchain import hub
import base64 


from config.config import API_KEYS
from models.llm import get_llm_provider
from utils.rag import process_uploaded_files
from utils.web_search import get_web_search_tool

st.set_page_config(
    page_title="Astra: AI Research Assistant",
    page_icon="🔬",
    layout="wide"
)

def set_gradient_background():
    """
    Sets a linear gradient background for the Streamlit app.
    """
    css = """
    <style>
    [data-testid="stAppViewContainer"] {
        background-image: linear-gradient(to right, #021E30FF, #00A8E0FF);
        background-size: cover;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0);
    }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

set_gradient_background()




st.title("🔬 Astra: Your AI Research Assistant")
st.caption("Chat with your documents, the web, or both.")



def get_response_mode_prompt(mode: str) -> str:
    """ (Task 3) Returns a system prompt instruction based on the selected mode. """
    if mode == "Detailed":
        return "You must provide detailed, in-depth, and comprehensive answers. " \
               "Explain concepts, provide context, and elaborate on your points."
    else:
        return "You must provide concise, short, and to-the-point answers. " \
               "Be brief and summarize information."

def initialize_agent(llm, tools, system_prompt_str: str):
    """Initializes the LangChain agent and executor."""
    try:
   
        prompt = hub.pull("hwchase17/openai-tools-agent") 
    
        prompt.messages[0] = SystemMessage(content=system_prompt_str)
      
        agent = create_tool_calling_agent(llm, tools, prompt)
    
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,  
            handle_parsing_errors=True
        )
        return agent_executor
    except Exception as e:
        st.error(f"Error initializing agent: {e}")
        return None


if "messages" not in st.session_state:
    st.session_state.messages = [
        AIMessage(content="Hello! I am Astra. Upload your research PDFs, and I can answer questions about them. "
                          "Or, enable web search to ask about current events.")
    ]
if "agent_executor" not in st.session_state:
    st.session_state.agent_executor = None
if "llm" not in st.session_state:
    st.session_state.llm = None
if "retriever" not in st.session_state:
    st.session_state.retriever = None


with st.sidebar:
    st.header("Configuration")
    

    provider = st.selectbox(
        "Choose LLM Provider",
        ("OpenRouter (Llama 4)", "Google Gemini"), 
        key="provider"
    )


    api_key_name = provider.lower()
    if api_key_name == "google gemini":
        api_key_name = "gemini"
    elif api_key_name == "openrouter (llama 4)": 
        api_key_name = "openrouter"
        
    API_KEY = API_KEYS.get(api_key_name)
    
    if not API_KEY:
        st.warning(f"Please set your {provider} API key in the .env file.")
        st.stop()


    st.subheader("Local Knowledge Base (RAG)")
    st.caption("Uses a free, local embedding model.")
    uploaded_files = st.file_uploader(
        "Upload your PDF documents",
        type="pdf",
        accept_multiple_files=True,
        key="file_uploader"
    )


    st.subheader("External Tools")
    enable_web_search = st.checkbox(
        "Enable Web Search",
        value=False,
        key="web_search"
    )
    

    st.subheader("Response Style")
    response_mode = st.radio(
        "Select response detail",
        ("Concise", "Detailed"),
        key="response_mode",
        horizontal=True
    )
    

    if st.button("Clear Chat History"):
        st.session_state.messages = [
            AIMessage(content="Chat history cleared. How can I help you?")
        ]
        st.session_state.retriever = None
        st.rerun()


llm_state_key = f"llm_{provider}"
if llm_state_key not in st.session_state or st.session_state[llm_state_key] is None:
    st.session_state.llm = get_llm_provider(provider, API_KEY)
else:
    st.session_state.llm = st.session_state[llm_state_key]


if uploaded_files and st.session_state.retriever is None:
   
    st.session_state.retriever = process_uploaded_files(uploaded_files)

    if st.session_state.retriever:
        st.success("Documents processed successfully! You can now query your local knowledge base.")

tools = []
if st.session_state.retriever:
    retriever_tool = create_retriever_tool(
        st.session_state.retriever,
        "local_knowledge_base_search",
        "Search your uploaded local documents (PDFs) for information. "
        "Use this tool to answer questions about your specific research papers."
    )
    tools.append(retriever_tool)

if enable_web_search:
    web_search_tool = get_web_search_tool(API_KEYS.get("tavily"))
    if web_search_tool:
        tools.append(web_search_tool)



base_prompt = "You are a helpful AI research assistant named Astra."
response_style_prompt = get_response_mode_prompt(response_mode)

tool_instructions = ""
if tools:
    
    tool_list = [tool.name for tool in tools]
    
    rag_instruction = ""
    if "local_knowledge_base_search" in tool_list:
        rag_instruction = (
            "1.  **PRIORITY 1: Search local files.** You MUST use the `local_knowledge_base_search` tool first for any questions about 'the document', 'the PDF', 'my files', or any specific content or projects. \n"
            "2.  **CITE YOUR SOURCE.** If you find the answer using this tool, you **MUST** begin your response with 'According to the uploaded documents...' or 'Based on the PDF you provided...'.\n"
        )

    web_instruction = ""
    if "web_search_tool" in tool_list:
        web_instruction = (
            "3.  **PRIORITY 2: Search the web.** If, and ONLY IF, you cannot find the answer in the documents (using `local_knowledge_base_search`), you may then use the `web_search_tool` for current events or general knowledge. \n"
        )
    
    fallback_instruction = "4.  **PRIORITY 3: General Knowledge.** If no tool provides a relevant answer, use your own internal knowledge."

    tool_instructions = (
        "You have access to special tools and you MUST follow this strict order of operations:\n"
        f"{rag_instruction}"
        f"{web_instruction}"
        f"{fallback_instruction}"
    )
else:
    tool_instructions = "You are in a general chat mode. You do not have access to any files or web search."

system_prompt = f"{base_prompt}\n\n{tool_instructions}\n\n{response_style_prompt}"


if st.session_state.llm:
    st.session_state.agent_executor = initialize_agent(
        st.session_state.llm,
        tools,
        system_prompt
    )
else:
    st.warning("LLM not initialized. Please select a provider and ensure API key is set.")


for message in st.session_state.messages:
    if isinstance(message, AIMessage):
        with st.chat_message("AI", avatar="🔬"):
            st.markdown(message.content)
    elif isinstance(message, HumanMessage):
        with st.chat_message("Human", avatar="👤"):
            st.markdown(message.content)


if prompt := st.chat_input("Ask about your docs or search the web..."):
    st.session_state.messages.append(HumanMessage(content=prompt))
    with st.chat_message("Human", avatar="👤"):
        st.markdown(prompt)

    with st.chat_message("AI", avatar="🔬"):
        with st.spinner("Astra is thinking..."):
            try:
                if st.session_state.agent_executor:
                    chat_history = [
                        msg for msg in st.session_state.messages if not isinstance(msg, SystemMessage)
                    ][:-1]
                    
                    response = st.session_state.agent_executor.invoke({
                        "input": prompt,
                        "chat_history": chat_history
                    })
                    ai_response = response.get("output", "I'm sorry, I couldn't find an answer.")
                
                elif st.session_state.llm and not tools:
                    all_messages = [SystemMessage(content=system_prompt)] + st.session_state.messages
                    response = st.session_state.llm.invoke(all_messages)
                    ai_response = response.content
                
                else:
                    ai_response = "Please configure an LLM provider in the sidebar."

                st.markdown(ai_response)
                st.session_state.messages.append(AIMessage(content=ai_response))

            except Exception as e:
                error_message = f"An error occurred: {e}"
                st.error(error_message)
                st.session_state.messages.append(AIMessage(content=error_message))
