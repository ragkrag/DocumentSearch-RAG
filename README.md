A **Streamlit-based Retrieval-Augmented Generation (RAG) chatbot** built using **LangChain** and **OpenAI**, designed to answer geophysical questions using a contextual knowledge base.

---

## 🚀 Features

* 🔍 **RAG Pipeline** using LangChain
* 🧠 **Context-aware Q&A** with chat history
* 💬 **Conversational memory** via Streamlit session state
* 📚 **Vector search** powered by ChromaDB
* 🤖 **LLM integration** using OpenAI (GPT-4o-mini)
* 📄 **Source-aware answers** with references
* 📐 **Supports mathematical equations** in Markdown

---

## 🏗️ Architecture

```
User Input → Chat History → Contextualized Query
        ↓
   Retriever (ChromaDB)
        ↓
   Relevant Documents
        ↓
   LLM (OpenAI GPT-4o-mini)
        ↓
   Answer + References
```

---

## 📂 Project Structure

```
.
├── app.py                      # Main Streamlit application
├── info.yml                    # API key configuration
├── data/
│   └── chroma_CREWES.db        # Chroma vector database
├── images/
│   └── CCL.png                 # App icon/logo
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone <your-repo-url>
cd <repo-folder>
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🔑 Configuration

Create an `info.yml` file:

```yaml
openai: "your-openai-api-key"
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Then open your browser at:

```
http://localhost:8501
```

---

## 🧠 How It Works

### 1. Embeddings

* Uses `text-embedding-3-small` to convert documents into vectors

### 2. Vector Store

* ChromaDB stores embeddings locally

### 3. Retrieval

* Top `k=6` relevant chunks are retrieved per query

### 4. Contextual Query Reformulation

* Reformulates user questions using chat history

### 5. Answer Generation

* Uses GPT-4o-mini to generate grounded responses
* Only answers if context is available

---

## 💡 Prompt Design

### Contextualization Prompt

* Converts follow-up questions into standalone queries

### QA Prompt

* Ensures:

  * Context-based answers only
  * No hallucination
  * Markdown-compatible output
  * Equation formatting with `$` and `$$`
  * Source references included

---

## 📌 Example Use Cases

* Geophysical data interpretation
* Academic research assistance
* Domain-specific knowledge retrieval
* Interactive Q&A over custom datasets

---

## ⚠️ Limitations

* Requires pre-built Chroma vector database
* Answers limited to indexed content
* OpenAI API usage costs apply

---

## 🛠️ Future Improvements

* Add document upload UI
* Support multiple knowledge bases
* Improve citation formatting
* Add authentication & user sessions
* Deploy on cloud (Streamlit Cloud / AWS)

---

## 🤝 Contributing

Contributions are welcome! Feel free to:

* Open issues
* Submit pull requests
* Suggest improvements

---

## 📜 License

This project is licensed under the MIT License.

---

## 🙌 Acknowledgements

* [LangChain](https://www.langchain.com/)
* [OpenAI](https://platform.openai.com/)
* [Streamlit](https://streamlit.io/)
* [ChromaDB](https://www.trychroma.com/)

---

