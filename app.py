import os
import warnings
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

# Suppress deprecation and sunsetting warnings to keep console output clean
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from ingest import run_ingestion

# Load environment variables
load_dotenv()

app = Flask(__name__)
UPLOAD_FOLDER = 'data'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB limit

# Ensure data directory exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Initialize Gemini Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vector_db = None
qa_chain = None

def init_qa_chain():
    """
    Attempts to load the FAISS vector store locally and builds the retrieval QA chain.
    If the index does not exist, leaves vector_db and qa_chain as None.
    """
    global vector_db, qa_chain
    vectorstore_dir = "vectorstore"
    index_file = os.path.join(vectorstore_dir, "index.faiss")
    
    if os.path.exists(index_file):
        print("Loading existing FAISS vector store...")
        try:
            vector_db = FAISS.load_local(
                vectorstore_dir,
                embeddings,
                allow_dangerous_deserialization=True
            )
            # Retrieve the top 4 most relevant chunks
            retriever = vector_db.as_retriever(
                search_type="similarity",
                search_kwargs={"k": 4}
            )
            
            # Setup Gemini model
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                temperature=0
            )
            
            # Create modern document prompt chain
            prompt = ChatPromptTemplate.from_template("""
You are an expert AI assistant specialized in analyzing PDF documents.
Answer the following question based only on the provided context.
If the answer is not contained in the context, say "I cannot find the answer in the provided documents."
Be professional, clear, and direct.

<context>
{context}
</context>

Question: {input}
""")
            
            document_chain = create_stuff_documents_chain(llm, prompt)
            qa_chain = create_retrieval_chain(retriever, document_chain)
            print("QA chain successfully initialized.")
        except Exception as e:
            print(f"Error loading vector store: {e}")
            vector_db = None
            qa_chain = None
    else:
        print("No vector store found. Awaiting document ingestion...")
        vector_db = None
        qa_chain = None

# Initialize QA chain on application startup
init_qa_chain()

@app.route("/")
def home():
    """
    Renders the main dashboard interface. Pass the list of uploaded PDFs
    and the status of the vector store to display appropriate UI states.
    """
    pdf_files = []
    if os.path.exists(UPLOAD_FOLDER):
        pdf_files = [f for f in os.listdir(UPLOAD_FOLDER) if f.lower().endswith('.pdf')]
    
    return render_template(
        "index.html",
        pdf_files=pdf_files,
        index_loaded=(vector_db is not None)
    )

@app.route("/upload", methods=["POST"])
def upload_file():
    """
    Endpoint to upload a PDF file to the data/ folder.
    """
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part in request"}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No file selected"}), 400
        
    if file and file.filename.lower().endswith('.pdf'):
        filename = secure_filename(file.filename)
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(save_path)
        return jsonify({
            "success": True, 
            "filename": filename,
            "message": f"Successfully uploaded {filename}"
        })
        
    return jsonify({"success": False, "error": "Only PDF files are allowed"}), 400

@app.route("/delete-pdf", methods=["POST"])
def delete_pdf():
    """
    Endpoint to delete an uploaded PDF file from the data/ folder.
    """
    data = request.get_json() or {}
    filename = data.get("filename")
    
    if not filename:
        return jsonify({"success": False, "error": "No filename provided"}), 400
        
    filename = secure_filename(filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    if os.path.exists(file_path):
        os.remove(file_path)
        return jsonify({"success": True, "message": f"Deleted {filename}"})
        
    return jsonify({"success": False, "error": "File not found"}), 404

@app.route("/ingest", methods=["POST"])
def ingest_documents():
    """
    Triggers document loading, chunking, embedding, FAISS indexing,
    and updates the active vector store in-memory.
    """
    success = run_ingestion(data_dir=UPLOAD_FOLDER, vectorstore_path="vectorstore")
    
    if success:
        init_qa_chain()  # Reload in-memory FAISS store
        return jsonify({
            "success": True, 
            "message": "Vector store successfully built and loaded!"
        })
    else:
        return jsonify({
            "success": False, 
            "error": "Ingestion failed. Ensure you have PDFs uploaded in your 'data/' folder."
        })

@app.route("/chat", methods=["POST"])
def chat():
    """
    Main QA chatbot endpoint. Receives queries, runs RAG chain,
    and extracts citation sources.
    """
    global qa_chain
    
    if not qa_chain:
        return jsonify({
            "error": "The vector database has not been initialized. Please upload PDFs and index them first."
        }), 400
        
    data = request.get_json() or {}
    question = data.get("message")
    
    if not question:
        return jsonify({"error": "No message provided"}), 400
        
    try:
        # Run modern LangChain retrieval chain
        result = qa_chain.invoke({
            "input": question
        })
        
        answer = result.get("answer", "No answer found.")
        
        # Extract sources from retrieved document chunks
        sources = []
        seen_snippets = set()
        for doc in result.get("context", []):
            source_file = doc.metadata.get("source", "Unknown Source")
            page_num = doc.metadata.get("page", 0) + 1  # 1-indexed for display
            snippet = doc.page_content.strip()
            
            # Avoid duplicate context snippets
            if snippet not in seen_snippets:
                seen_snippets.add(snippet)
                sources.append({
                    "source": source_file,
                    "page": page_num,
                    "content": snippet[:350] + ("..." if len(snippet) > 350 else "")
                })
                
        return jsonify({
            "answer": answer,
            "sources": sources
        })
        
    except Exception as e:
        return jsonify({"error": f"Internal query execution error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)