
import streamlit as st
from huggingface_hub import hf_hub_download
from langchain_community.chat_models import ChatLlamaCpp
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

st.set_page_config(page_title="AI & Data Science Assistant", page_icon="🤖")
st.title("AI & Data Science Assistant")

# 1. Model
@st.cache_resource
def load_model():
    path = hf_hub_download(
        repo_id="tensorblock/Qwen2.5-0.5B-Instruct-GGUF",
        filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
    )
    return ChatLlamaCpp(
        model_path=path,
        n_ctx=2048,
        n_threads=2,
        n_gpu_layers=0,
        max_tokens=256,
        temperature=0.4,
        streaming=True,
        verbose=False
    )

llm = load_model()

# 2. System Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert AI and Data Science assistant. Explain Python, ML and DL accurately with clear examples."),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

# 3. Memory
if "store" not in st.session_state:
    st.session_state.store = {}

if "session_id" not in st.session_state:
    st.session_state.session_id = "user_session"

def get_history(session_id):
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = InMemoryChatMessageHistory()
    return st.session_state.store[session_id]

chain = RunnableWithMessageHistory(
    prompt | llm,
    get_history,
    input_messages_key="question",
    history_messages_key="history"
)

# 4. Display History
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 5. Streaming
if question := st.chat_input("Ask about AI & Data Science..."):
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        def generate():
            for chunk in chain.stream(
                {"question": question},
                config={"configurable": {"session_id": st.session_state.session_id}}
            ):
                if chunk.content:
                    yield chunk.content

        response = st.write_stream(generate())

    st.session_state.messages.append({"role": "assistant", "content": response})

# 6. Clear Memory
if st.sidebar.button("Clear Conversation"):
    st.session_state.messages = []
    st.session_state.store = {}
    st.rerun()
