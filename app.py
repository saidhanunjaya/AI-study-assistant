import streamlit as st
import tempfile
import os
from rag import load_and_index_pdf, get_answer

st.set_page_config(
    page_title="StudyMind AI",
    page_icon="🎓",
    layout="wide"
)

# Sidebar
with st.sidebar:
    st.title("🎓 StudyMind AI")
    st.markdown("Your intelligent study assistant")
    st.divider()

    uploaded_files = st.file_uploader(
        "Upload Study Materials (PDFs)",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:
        st.success(f"✅ {len(uploaded_files)} file(s) uploaded")
        for f in uploaded_files:
            st.caption(f"📄 {f.name}")

    st.divider()

    # Clear chat button
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.session_state.pop("vectorstore", None)
        st.rerun()

    st.caption("Built with LangChain + Groq + ChromaDB")

# Main area
st.title("🎓 StudyMind AI")
st.markdown("Upload your study notes and ask anything!")

if uploaded_files:
    # Index all PDFs only once
    if "vectorstore" not in st.session_state:
        with st.spinner("📖 Reading and indexing your study materials..."):
            temp_paths = []
            for uploaded_file in uploaded_files:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
                    f.write(uploaded_file.read())
                    temp_paths.append((f.name, uploaded_file.name))

            vectorstore = load_and_index_pdf(temp_paths)
            st.session_state.vectorstore = vectorstore
        st.success("✅ Study materials ready! Ask your questions below.")

    # Chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Show previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "sources" in msg and msg["sources"]:
                with st.expander("📚 View Sources"):
                    for src in msg["sources"]:
                        st.caption(f"📄 **{src['file']}** — Page {src['page']}")

    # Chat input
    question = st.chat_input("Ask anything about your study material...")

    if question:
        with st.chat_message("user"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = get_answer(st.session_state.vectorstore, question)
                answer = result["answer"]
                sources = result["sources"]
            st.write(answer)
            if sources:
                with st.expander("📚 View Sources"):
                    for src in sources:
                        st.caption(f"📄 **{src['file']}** — Page {src['page']}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })

else:
    st.info("👈 Upload your PDF study materials from the sidebar to get started!")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("📄 Upload PDFs", "Multiple supported")
    with col2:
        st.metric("💬 Ask Questions", "Natural language")
    with col3:
        st.metric("📚 Get Sources", "Page citations")