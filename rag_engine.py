# =========================================================
# ✅ RAG Engine for ShareBite (Render-Optimized)
# =========================================================

import os
from dotenv import load_dotenv
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.text_splitter import CharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

# =========================================================
# ✅ Fix: Create cache folder for Render (model download)
# =========================================================
os.makedirs('/opt/render/project/src/.cache', exist_ok=True)
os.environ['TRANSFORMERS_CACHE'] = '/opt/render/project/src/.cache'
os.environ['HF_HOME'] = '/opt/render/project/src/.cache'

# =========================================================
# ✅ Load environment variables (.env)
# =========================================================
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN", "")

print("🔐 Loaded HF Token:", hf_token[:10] + "..." if hf_token else "Not found")

# =========================================================
# ✅ Build or Load Vector Store
# =========================================================
def build_or_load_vectorstore():
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    if os.path.exists("vectorStore"):
        print("✅ Loading existing vector store...")
        return FAISS.load_local("vectorStore", embeddings, allow_dangerous_deserialization=True)

    print("🧠 Creating new vector store from sharebite_info.txt...")
    with open("sharebite_info.txt", "r", encoding="utf-8") as f:
        text = f.read()

    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = text_splitter.split_text(text)

    db = FAISS.from_texts(chunks, embeddings)
    db.save_local("vectorStore")
    print("✅ Vector store created and saved!")

    return db


# =========================================================
# ✅ Load RAG Engine Retriever
# =========================================================
def load_rag_engine():
    db = build_or_load_vectorstore()
    return db.as_retriever(search_kwargs={"k": 3})


# =========================================================
# ✅ Get Answer Function
# =========================================================
def get_answer(query):
    try:
        print("🔍 Inside get_answer()")
        print("Query:", query)

        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

        print("✅ Loading vector store...")
        vectorstore = FAISS.load_local("vectorStore", embeddings, allow_dangerous_deserialization=True)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

        # -----------------------------------------------------
        # 🔥 Fix: Use flan-t5-base (works on Render Free tier)
        # -----------------------------------------------------
        print("🧩 Initializing HuggingFace flan-t5-base model...")
        pipe = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            tokenizer="google/flan-t5-base",
            max_length=256,
            temperature=0.3
        )

        model = HuggingFacePipeline(pipeline=pipe)

        print("⚙️ Creating RetrievalQA chain...")
        qa_chain = RetrievalQA.from_chain_type(
            llm=model,
            retriever=retriever,
            chain_type="stuff"
        )

        print("🚀 Generating answer...")
        return qa_chain.run(query)

    except Exception as e:
        print("❌ Error in get_answer():", e)
        return "Error while generating answer."


# =========================================================
# ✅ Manual Console Test
# =========================================================
if __name__ == "__main__":
    while True:
        q = input("\nAsk me: ")
        if q.lower() in ["exit", "quit"]:
            break
        print("🤖", get_answer(q))
