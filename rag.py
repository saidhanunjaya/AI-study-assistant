import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

def load_and_index_pdf(pdf_paths):
    all_documents = []

    # Support both single path and list of (path, original_name) tuples
    if isinstance(pdf_paths, str):
        pdf_paths = [(pdf_paths, pdf_paths)]

    for path, original_name in pdf_paths:
        loader = PyPDFLoader(path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["filename"] = original_name
        all_documents.extend(docs)
        print(f"Loaded {len(docs)} pages from {original_name}")

    # Split into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(all_documents)
    print(f"Total chunks: {len(chunks)}")

    # Local embeddings
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(chunks, embeddings)
    print("Vectorstore created!")

    return vectorstore


def get_answer(vectorstore, question):
    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template("""
    You are StudyMind AI, a helpful study assistant for students preparing for exams.
    Answer the question based on the context below.
    
    Special instructions:
    - If asked for "10 marks" or "long answer" questions, give detailed 
      explanations with points, examples and diagrams description
    - If asked for "2 marks" or "short answer" questions, give brief crisp answers
    - If asked for "important questions", list the most important topics from context
    - If asked to "explain", give a thorough explanation with examples
    - Always be helpful even if exact phrase not found — use related context
    - Only say "I couldn't find this" if topic is completely absent from context

    Context: {context}

    Question: {question}

    Answer:
    """)

    # Get sources
    relevant_docs = retriever.invoke(question)
    seen = set()
    sources = []
    for doc in relevant_docs:
        page = doc.metadata.get("page", 0) + 1
        filename = doc.metadata.get("filename", "unknown")
        key = f"{filename}-{page}"
        if key not in seen:
            seen.add(key)
            sources.append({"page": page, "file": filename})

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke(question)
    return {"answer": answer, "sources": sources}