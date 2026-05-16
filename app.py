import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Streamlit page config
st.set_page_config(page_title="AI PDF Chatbot")

# Title
st.title("📄 AI PDF Chatbot")

# Upload PDF
pdf = st.file_uploader("Upload your PDF", type="pdf")

if pdf is not None:

    # Read PDF
    pdf_reader = PdfReader(pdf)

    text = ""

    for page in pdf_reader.pages:
        extracted_text = page.extract_text()

        if extracted_text:
            text += extracted_text

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)

    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create FAISS vector store
    vector_store = FAISS.from_texts(chunks, embeddings)

    # User question
    question = st.text_input("Ask a question from the PDF")

    if question:

        # Similarity search
        docs = vector_store.similarity_search(question)

        # Convert docs into context
        context = "\n".join([doc.page_content for doc in docs])

        st.write("### Answer:")

        if docs:

            answer = docs[0].page_content

            sentences = answer.split(".")

            question_words = [
                word.lower()
                for word in question.split()
                if len(word) > 3
            ]

            found = False

            for sentence in sentences:

                sentence_lower = sentence.lower()

                if any(word in sentence_lower for word in question_words):
                    st.write(sentence.strip())
                    found = True

            if not found:
                st.write("Relevant information found in PDF.")
                st.write(answer)

        else:
            st.write("No relevant answer found in PDF.")