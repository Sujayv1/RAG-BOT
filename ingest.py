import os
import time
import warnings
from typing import List
from dotenv import load_dotenv

# Suppress deprecation and sunsetting warnings to keep console output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS

# Load environment variables
load_dotenv()

class RateLimitedEmbeddings(GoogleGenerativeAIEmbeddings):
    """
    A wrapper around GoogleGenerativeAIEmbeddings that batches embedding calls
    and implements retry logic with backoff when encountering 429 rate limits.
    """
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        batch_size = 20
        all_embeddings = []
        total_batches = (len(texts) - 1) // batch_size + 1
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            current_batch = i // batch_size + 1
            print(f"Embedding batch {current_batch}/{total_batches} ({len(batch_texts)} chunks)...")
            
            # Retry mechanism for 429 rate limit
            for attempt in range(5):
                try:
                    # Call standard embedding implementation for the small batch
                    batch_embeds = super().embed_documents(batch_texts)
                    all_embeddings.extend(batch_embeds)
                    break
                except Exception as e:
                    err_msg = str(e)
                    if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                        wait_time = 15 * (attempt + 1)
                        print(f"Rate limited (429). Retrying in {wait_time}s... (Attempt {attempt + 1}/5)")
                        time.sleep(wait_time)
                    else:
                        # Raise any other error immediately
                        raise e
            
            # Small delay between successful batches to prevent rate limits
            if i + batch_size < len(texts):
                time.sleep(2)
                
        return all_embeddings

def run_ingestion(data_dir="data", vectorstore_path="vectorstore"):
    """
    Scans the data directory for all PDFs, chunks them, generates embeddings,
    and builds/updates the local FAISS vector store.
    """
    # Create the data directory if it doesn't exist
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f"Created directory: {data_dir}/")

    # Find all PDF files in the data directory
    pdf_files = [f for f in os.listdir(data_dir) if f.lower().endswith(".pdf")]

    if not pdf_files:
        print("[WARNING] No PDF files found in the 'data' directory. Please place one or more PDFs there.")
        return False

    print(f"Found {len(pdf_files)} PDF(s) to process: {', '.join(pdf_files)}")

    documents = []
    for pdf_file in pdf_files:
        pdf_path = os.path.join(data_dir, pdf_file)
        print(f"Loading: {pdf_file}...")
        try:
            loader = PyPDFLoader(pdf_path)
            pages = loader.load()
            # Ensure metadata has the file name as the source
            for page in pages:
                page.metadata["source"] = pdf_file
            documents.extend(pages)
        except Exception as e:
            print(f"Error loading {pdf_file}: {str(e)}")

    if not documents:
        print("Error: No documents could be successfully loaded.")
        return False

    print(f"Total pages loaded: {len(documents)}")

    # Split into chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Created {len(chunks)} chunks")

    # Initialize RateLimitedEmbeddings (updated model name)
    print("Initializing Google Generative AI Embeddings with Rate Limiter...")
    embeddings = RateLimitedEmbeddings(
        model="models/gemini-embedding-001"
    )

    # Create FAISS Vector Store
    print("Building FAISS vector database...")
    try:
        vector_store = FAISS.from_documents(
            documents=chunks,
            embedding=embeddings
        )
        
        # Save Vector Store locally
        vector_store.save_local(vectorstore_path)
        print(f"Vector store saved successfully to '{vectorstore_path}/'!")
        print("Ingestion completed successfully!")
        return True
    except Exception as e:
        print(f"Error building vector database: {str(e)}")
        return False

if __name__ == "__main__":
    run_ingestion()