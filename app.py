import streamlit as st
import tempfile
import os
from rag import load_and_index_pdf, get_answer

st.set_page_config(page_title="📄 RAG Chatbot", layout="centered")
st.title("📄 Chat with your PDF")
st.markdown("Upload any PDF and ask questions about it!")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_file:
    # Save temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(uploaded_file.read())
        temp_path = f.name

    # Index the PDF
    with st.spinner("📖 Reading and indexing your PDF..."):
        vectorstore = load_and_index_pdf(temp_path)
    st.success("✅ PDF ready! Ask your questions below.")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Show previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Chat input
    question = st.chat_input("Ask something about your PDF...")

    if question:
        with st.chat_message("user"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = get_answer(vectorstore, question)
            st.write(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})