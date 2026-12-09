
import streamlit as st
import os
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

st.set_page_config(
    page_title="AI & Data Science Assistant",
    page_icon="🤖"
)

st.title("AI & Data Science Assistant")
st.caption("Your intelligent learning assistant")

# Hugging Face Token
HF_TOKEN = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN", ""))

if not HF_TOKEN:
    st.error("Please configure your Hugging Face API Token.")
    st.stop()

# Model
@st.cache_resource
def load_model():
    llm = HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-1.5B-Instruct",
        task="text-generation",
        huggingfacehub_api_token=HF_TOKEN,
        max_new_tokens=512,
        do_sample=False
    )
    return ChatHuggingFace(llm=llm)

llm = load_model()

# System Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert AI and Data Science assistant. Explain Python, ML and DL accurately with clear examples."),
    MessagesPlaceholder("history"),
    ("human", "{question}")
])

chain = prompt | llm

# Memory
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Chat Interface
if question := st.chat_input("Ask about AI, Python or Data Science..."):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    history = []
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            history.append(HumanMessage(content=msg["content"]))
        else:
            history.append(AIMessage(content=msg["content"]))

    with st.chat_message("assistant"):
        response = st.write_stream(
            chunk.content
            for chunk in chain.stream({
                "history": history,
                "question": question
            })
            if chunk.content
        )

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
