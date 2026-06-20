# AI PDF Assistant - RAG Chatbot

An elegant, modern Retrieval-Augmented Generation (RAG) web application built using **LangChain**, **Flask**, and **FAISS**. This application allows users to upload multiple PDF documents (e.g., lecture notes, manuals, research papers), index them using Gemini Embeddings, and chat with an AI assistant that answers questions based on the uploaded files and cites exact source pages.

---

## ✨ Features

- **Multi-PDF Ingestion**: Dynamically walks the `data/` directory to load, chunk, and index all PDF files.
- **Robust Rate-Limited Embeddings**: Incorporates a custom `RateLimitedEmbeddings` wrapper that handles Gemini API free-tier quotas (`429 Resource Exhausted`) using automatic batching and exponential retry backoff.
- **Modern QA Chain**: Powered by the modern LangChain `create_retrieval_chain` combined with `gemini-2.5-flash`.
- **Premium Dark UX/UI Dashboard**: Rebuilt with deep dark aesthetics, responsive layout, drag-and-drop file uploading, file management, and dynamic indexing without server restarts.
- **Collapsible Citations**: Displays context snippets and lists the exact source file and page numbers retrieved for every answer.

---

## 🛠️ Tech Stack

- **Core**: Python, Flask
- **AI/LLM Framework**: LangChain, LangChain-Classic
- **Vector Database**: FAISS (Facebook AI Similarity Search)
- **Embedding Model**: `models/gemini-embedding-001`
- **Chat Model**: `gemini-2.5-flash`
- **Frontend**: HTML5, Vanilla CSS3 (Outfit & Inter Google Fonts)

---

## 📂 Project Structure

```text
├── data/                  # Directory containing uploaded PDFs
├── templates/             # Flask HTML templates
│   └── index.html         # Premium dark-themed chat interface
├── vectorstore/           # Locally saved FAISS database indices
├── app.py                 # Flask server & RAG QA endpoints
├── ingest.py              # PDF extraction & FAISS indexing script
├── requirements.txt       # Python package dependencies
└── .env                   # API keys and environment variables
```

---

## 🚀 Setup & Installation

### 1. Clone the Project
Open a terminal in your workspace and ensure you are in the project folder.

### 2. Set Up a Virtual Environment (Optional but Recommended)
```bash
# Create a virtual environment
python -m venv venv

# Activate on Windows (Command Prompt / PowerShell)
.\venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a file named `.env` in the root directory (if it doesn't already exist) and add your Google Gemini API Key:
```env
GOOGLE_API_KEY=your_actual_gemini_api_key_here
```

---

## 🎮 How to Run

### Option A: Complete Web Dashboard (Recommended)
You can launch the complete Flask web application which handles upload, deletion, indexing, and chat directly inside the browser:

1. Launch the web server:
   ```bash
   python app.py
   ```
2. Open your browser and navigate to:
   ```text
   http://127.0.0.1:5000
   ```
3. Drag & drop or upload one or more PDFs in the sidebar.
4. Click **"Index Documents"** to generate embeddings and build the vector database.
5. Start asking questions in the chat!

### Option B: Command Line Ingestion
If you prefer placing PDF files directly in the `data/` folder and indexing them from the terminal:

1. Place your PDFs inside the `data/` folder.
2. Execute the ingestion script:
   ```bash
   python ingest.py
   ```
3. The script will output processing batches, handle API rate limits, and save the database to `vectorstore/`.
4. Run `python app.py` to start chatting with the newly created index.
