Aerospace RAG Assistant

Ask natural language questions over aerospace documents and get 
precise, source-grounded answers with live quality evaluation.

Tech Stack
- LLM: Ollama (llama3.2) — fully local, zero API cost
- Embeddings: nomic-embed-text
- Vector Store: FAISS with local persistence
- Framework: LangChain
- Evaluation: RAGAS (faithfulness + answer relevancy)
- Frontend: Streamlit

Run Locally
pip install -r requirements.txt
ollama pull llama3.2
ollama pull nomic-embed-text
streamlit run AERO_Space_Rag.py
