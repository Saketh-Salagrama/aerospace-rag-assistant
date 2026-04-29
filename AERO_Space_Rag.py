import streamlit as st
import os
os.environ["OPENAI_API_KEY"] = "dummy"  # tricks RAGAS into not complaining

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_ollama import OllamaLLM, ChatOllama, OllamaEmbeddings
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA

dir_path = "vector_db"
dir_data = "data/"
st.title("RAG for AeroSpace")
@st.cache_resource
def llm_load():
    return OllamaLLM(model="llama3.2")
my_llm = llm_load()
@st.cache_resource
def embeds_load():
    return OllamaEmbeddings(model="nomic-embed-text")
embeds =embeds_load()
ragas_chat   = ChatOllama(model="llama3.2")
ragas_llm    = LangchainLLMWrapper(ragas_chat)
ragas_embeds = LangchainEmbeddingsWrapper(embeds)


@st.cache_resource
def load_vector_db():
    if os.path.exists(dir_path):
        st.sidebar.success("Retrieving from stored db....")
        return FAISS.load_local(dir_path, embeds, allow_dangerous_deserialization=True)
    else:
        with st.spinner("Wait loading the data to db"):
            loader = PyPDFDirectoryLoader(dir_data)
            data = loader.load()
            print("Tokenising")
            toke = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
            texts = toke.split_documents(data)
            print("Going to database")
            dbs = FAISS.from_documents(texts, embeds)
            dbs.save_local(dir_path)
            st.sidebar.success("Loaded to vector db")
            return dbs

vector_dbs = load_vector_db()

chain = RetrievalQA.from_chain_type(
    llm = my_llm,
    retriever = vector_dbs.as_retriever(),
    chain_type = "stuff"
)

x = st.chat_input("Eg.what is the orbit?")
if x:
    with st.chat_message("User"):
         st.markdown(x)
    with st.chat_message("RAG"):
         with st.spinner("Analysing Please wait 😊"):
             answer = chain.invoke(x)
             st.markdown(answer["result"])
    contexts = [doc.page_content for doc in vector_dbs.as_retriever().invoke(x)]
    test_data = {
    "question" : [x],
    "answer" : [answer["result"]],
    "contexts" : [contexts]}
    ragas_dataset = Dataset.from_dict(test_data)
    metrics = [faithfulness, answer_relevancy]
    for metric in metrics:
         metric.llm = ragas_llm
         metric.embeddings = ragas_embeds
        
    score = evaluate(ragas_dataset, metrics=metrics)
    col1, col2 = st.columns(2)
    faith_score     = score['faithfulness']
    relevancy_score = score['answer_relevancy']
    # handle both cases — float or list
    if isinstance(faith_score, list):
         faith_score = faith_score[0]
    if isinstance(relevancy_score, list):
         relevancy_score = relevancy_score[0]
    col1.metric("Faithfulness",     f"{faith_score:.2f}")
    col2.metric("Answer Relevancy", f"{relevancy_score:.2f}")


