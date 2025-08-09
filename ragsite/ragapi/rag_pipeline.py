import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Pinecone
import pinecone
from langchain.chains import RetrievalQA
from langchain_openai import ChatOpenAI
# Set keys from environment
from dotenv import load_dotenv
import os
load_dotenv()
from pinecone import Pinecone, ServerlessSpec

# Load env variables


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENVIRONMENT")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX")

# Create a Pinecone client instance
pc = Pinecone(api_key=PINECONE_API_KEY)

# You can now use the client, e.g., check if index exists

INDEX_NAME = PINECONE_INDEX_NAME
# Connect to the index


def process_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)

    # Create Pinecone index if doesn't exist
    if INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region=PINECONE_ENV)
    )

    index = pc.Index(INDEX_NAME)

    
    # Store documents to Pinecone
    Pinecone.from_documents(docs, embeddings, index_name=INDEX_NAME)
    print("✅ PDF processed and embedded into Pinecone.")

def answer_question(question):
    embeddings = OpenAIEmbeddings()
    index = pinecone.Index(INDEX_NAME)
    vectorstore = Pinecone(index, embeddings.embed_query, "text")
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    qa = RetrievalQA.from_chain_type(
        llm=ChatOpenAI(model_name="gpt-3.5-turbo"),
        retriever=retriever,
        return_source_documents=False
    )

    result = qa.run(question)
    return result