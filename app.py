import os

# Create a folder your app can write to
os.makedirs('/opt/render/project/src/.cache', exist_ok=True)

# Tell HuggingFace/transformers to use this folder
os.environ['TRANSFORMERS_CACHE'] = '/opt/render/project/src/.cache'
os.environ['HF_HOME'] = '/opt/render/project/src/.cache'

from flask import Flask
from rag_api import app as rag_app  # Import your Flask app from rag_api.py

app = rag_app  # Use your RAG API Flask app

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))  # Use Render's dynamic port
    app.run(host="0.0.0.0", port=port)