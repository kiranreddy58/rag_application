import os
import warnings
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
warnings.filterwarnings('ignore')
load_dotenv()

def get_vectorstore():
    docs_dir = os.path.join(os.path.dirname(__file__), "data", "docs")
    db_dir = os.path.join(os.path.dirname(__file__), "faiss_index")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    if os.path.exists(db_dir):
        return FAISS.load_local(db_dir, embeddings, allow_dangerous_deserialization=True)
    
    loader = DirectoryLoader(docs_dir, glob="**/*.txt", loader_cls=TextLoader, loader_kwargs={'encoding': 'utf-8'})
    documents = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    vectorstore = FAISS.from_documents(text_splitter.split_documents(documents), embeddings)
    vectorstore.save_local(db_dir)
    return vectorstore

def setup_rag_chain():
    retriever = get_vectorstore().as_retriever(search_kwargs={"k": 3})
    llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0)
    
    template = """Use the following pieces of retrieved context to answer the question.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Keep the answer concise and strictly factual according to the context.

Context:
{context}

Question: {question}

Helpful Answer:"""
    prompt = PromptTemplate.from_template(template)
    
    return (
        {"context": retriever | (lambda docs: "\n\n".join(d.page_content for d in docs)), "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    ), retriever

if __name__ == "__main__":
    chain, _ = setup_rag_chain()
    while True:
        query = input("Ask a question (or 'quit'): ")
        if query.lower() in ['quit', 'exit']:
            break
        print(chain.invoke(query))
