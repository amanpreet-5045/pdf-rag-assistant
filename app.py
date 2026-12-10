import os, tempfile, streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.load import dumps, loads

# 1. API Key (reads from Streamlit Secrets locally or in cloud)
try:
    os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    os.environ["GOOGLE_API_KEY"] = os.environ.get("GOOGLE_API_KEY", "")
st.set_page_config(page_title="PDF AI Assistant", page_icon="📄", layout="centered")


@st.cache_resource
def get_embedder():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


st.session_state.setdefault("step", "upload")
st.session_state.setdefault("chat", [])

# PAGE 1: UPLOAD & INDEX
if st.session_state.step == "upload":
    st.title("📄 Step 1: Upload Your PDF")
    pdf_file = st.file_uploader("Select a local PDF", type=["pdf"])

    if pdf_file and st.button("Process PDF ➔", type="primary"):
        with st.spinner("Indexing PDF..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(pdf_file.getvalue())
                tmp_path = tmp.name
            pages = PyPDFLoader(tmp_path).load()
            os.remove(tmp_path)

            chunks = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
                chunk_size=1000, chunk_overlap=200
            ).split_documents(pages)

            db = Chroma.from_documents(chunks, get_embedder())
            st.session_state.vec_ret = db.as_retriever(search_kwargs={"k": 5})
            bm25 = BM25Retriever.from_documents(chunks)
            bm25.k = 5
            st.session_state.kw_ret = bm25
            st.session_state.doc_name = pdf_file.name
            st.session_state.page_count = len(pages)
            st.session_state.chat = []
            st.session_state.step = "ask"
            st.rerun()

# PAGE 2: PROMPT & ANSWER
elif st.session_state.step == "ask":
    if "vec_ret" not in st.session_state or "kw_ret" not in st.session_state:
        st.session_state.step = "upload"
        st.rerun()

    vec_ret, kw_ret = st.session_state.vec_ret, st.session_state.kw_ret
    c1, c2 = st.columns([3, 1])
    c1.title("💬 Step 2: Ask Your PDF")
    c1.caption(
        f"File: **{st.session_state.doc_name}** ({st.session_state.page_count} pages)"
    )
    if c2.button("⬅ New PDF"):
        st.session_state.step = "upload"
        st.rerun()

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    q_prompt = ChatPromptTemplate.from_template(
        "Extract topic keywords and write 3 short search queries (no bullets/numbers) for:\n{question}"
    )
    gen_queries = (
        q_prompt
        | llm
        | StrOutputParser()
        | (lambda x: [s.strip() for s in x.splitlines() if s.strip()])
    )

    def hybrid_search(q_text: str):
        scores = {}
        for q in [q_text] + gen_queries.invoke({"question": q_text}):
            for docs in (vec_ret.invoke(q), kw_ret.invoke(q)):
                for rank, d in enumerate(docs):
                    key = dumps(d)
                    scores[key] = scores.get(key, 0) + 1 / (rank + 60)
        return [
            loads(k)
            for k, _ in sorted(scores.items(), key=lambda i: i[1], reverse=True)
        ][:6]

    ans_prompt = ChatPromptTemplate.from_template(
        "Answer using ONLY the PDF context below. Follow count/format limits (e.g. 'only two') and cite [Page X].\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    fmt = lambda docs: "\n\n".join(
        f"[Page {d.metadata.get('page', 0) + 1}]: {d.page_content}" for d in docs
    )
    chain = (
        {
            "context": RunnablePassthrough() | hybrid_search | fmt,
            "question": RunnablePassthrough(),
        }
        | ans_prompt
        | llm
        | StrOutputParser()
    )

    for m in st.session_state.chat:
        st.chat_message(m["role"]).markdown(m["content"])

    if user_q := st.chat_input("Ask a question about your PDF..."):
        st.session_state.chat.append({"role": "user", "content": user_q})
        st.chat_message("user").markdown(user_q)
        with st.chat_message("assistant"):
            with st.spinner("Searching PDF..."):
                reply = chain.invoke(user_q)
            st.markdown(reply)
            st.session_state.chat.append({"role": "assistant", "content": reply})
