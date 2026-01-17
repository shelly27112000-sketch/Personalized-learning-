import streamlit as st
import tempfile

from utils.pdf_loader import load_pdf
from utils.text_splitter import split_text
from utils.vector_store import create_vector_store
from utils.rag_chain import create_rag_chain

st.set_page_config(
    page_title="Personalized Learning AI",
    page_icon="📘",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}

.chat-user {
    background-color: #DCF8C6;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 10px;
    width: fit-content;
}

.chat-ai {
    background-color: #FFFFFF;
    padding: 12px;
    border-radius: 10px;
    margin-bottom: 10px;
    border: 1px solid #e0e0e0;
}

.footer {
    text-align: center;
    color: gray;
    font-size: 13px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)


st.set_page_config(page_title="Personalized Learning AI")

st.title("📘 Personalized Learning AI (PDF Chatbot)")

with st.sidebar:
    st.header("📂 Upload Study Material")
    uploaded_file = st.file_uploader(
        "Upload PDF",
        type="pdf"
    )

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    difficulty = st.selectbox(
        "Answer Style",
        ["Simple", "Detailed", "Exam-Oriented"]
    )

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        pdf_path = tmp.name

    with st.spinner("Reading and understanding your PDF..."):
        documents = load_pdf(pdf_path)
        chunks = split_text(documents)
        vectorstore = create_vector_store(chunks)
        rag_chain = create_rag_chain(vectorstore)

    st.success("PDF is ready! Ask questions below 👇")

    query = st.text_input("Ask a question from this PDF")

    if query:
        answer = rag_chain(query)
        st.write("### Answer")
        st.write(answer)

