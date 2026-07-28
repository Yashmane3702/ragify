import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
)

# ---------------- Sidebar ----------------

with st.sidebar:

    st.title("🤖 RAG Chatbot")

    st.markdown("---")

    st.write("### Tech Stack")

    st.write("✅ HuggingFace Embeddings")
    st.write("✅ ChromaDB")
    st.write("✅ Mistral AI")

    st.markdown("---")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- Load Models ----------------

@st.cache_resource
def load_rag():

    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    vectorstore = Chroma(
        persist_directory="chroma_db",
        embedding_function=embedding_model,
    )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 4,
            "fetch_k": 10,
            "lambda_mult": 0.5,
        },
    )

    llm = ChatMistralAI(
        model="mistral-small-2506"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say:

'I could not find the answer in the document.'
""",
            ),
            (
                "human",
                """Context:
{context}

Question:
{question}
""",
            ),
        ]
    )

    return retriever, llm, prompt


retriever, llm, prompt = load_rag()

# ---------------- UI ----------------

st.title("📄 RAG Chatbot")

st.caption("Ask questions about your documents.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:

    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input("Ask a question...")

if query:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": query,
        }
    )

    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents..."):

            try:

                docs = retriever.invoke(query)

                context = "\n\n".join(
                    doc.page_content for doc in docs
                )

                final_prompt = prompt.invoke(
                    {
                        "context": context,
                        "question": query,
                    }
                )

                response = llm.invoke(final_prompt)

                answer = response.content

                st.markdown(answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )

                with st.expander("📚 Retrieved Context"):

                    for i, doc in enumerate(docs, start=1):

                        st.markdown(f"### Chunk {i}")

                        st.write(doc.page_content)

                        if doc.metadata:
                            st.caption(doc.metadata)

            except Exception as e:

                st.error(str(e))