import faiss
import ollama 
import numpy as np 
import pandas as pd
import sentence_transformers
import streamlit as st 
# import Sqlite3

# Building the rag system 

st.title("Retrieval-Augmented Generation (RAG) System")
st.write("This is a simple RAG system that uses FAISS for document retrieval and Ollama for language generation.")
Document=[
    "This is a sample document. It contains information about a specific topic that can be used for retrieval-augmented generation (RAG) tasks. The content of this document is designed to provide context and background knowledge to enhance the performance of language models in generating relevant and accurate responses.",
    "Another document for RAG. This one focuses on a different aspect of the topic,",
    "providing additional insights and details that can be leveraged during the retrieval process. By incorporating multiple documents, the RAG system can access a broader range of information, leading to more comprehensive and informed outputs.",
    "The third document in the RAG system. It serves as a supplementary source of information",
]

embedder = sentence_transformers.SentenceTransformer("all-MiniLM-L6-v2")


doc_embeddings = embedder.encode(Document, convert_to_tensor=True)
index= faiss.IndexFlatL2(doc_embeddings.shape[1])
index.add(doc_embeddings.cpu().detach().numpy())

def rag_query(query, k=2):
    query_embedding = embedder.encode([query], convert_to_tensor=True)
    D, I = index.search(query_embedding.cpu().detach().numpy(), k)
    retrieved_docs = [Document[i] for i in I[0]]
    context = " ".join(retrieved_docs)
    response = ollama.generate(model="llama3", prompt=f"Context: {context}\n\nQuestion: {query}\n\nAnswer:")
    return context, response


if "message" not in st.session_state:
    st.session_state.message = [
        {"role": "system", "content": "Hello ! I am a RAG system. You can ask me questions"}
    ]

with st.sidebar: 
    if st.button("Clear Chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat cleared. How can I help?"}
        ]
        st.rerun()
    if st.button("New Chat"):
        st.session_state.messages = [
            {"role": "system", "content": "Hello ! I am a RAG system. You can ask me questions"}
        ]
        st.rerun()

for message in st.session_state.message:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

def generate_response(user_input):
    context, response = rag_query(user_input)
    return context, response['response']        

if prompt := st.chat_input("Ask me anything about RAG system"):
    st.session_state.message.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    context, response = generate_response(prompt)
    st.session_state.message.append({"role": "assistant", "content": response})
    with st.chat_message("assistant"):
        st.markdown(response)
