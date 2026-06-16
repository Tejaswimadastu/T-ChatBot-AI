# 🤖 T-Chatbot AI

T-Chatbot AI is an AI-powered Multi-PDF Assistant built using Gemini AI, FAISS, Sentence Transformers, and Streamlit. It allows users to upload multiple PDF documents and interact with them through intelligent conversations using Retrieval-Augmented Generation (RAG).

The platform also includes ATS Resume Analysis, Resume vs Job Description Matching, Study Plan Generation, Interview Question Generation, and Voice-Based Mock Interview support.

---

## 🚀 Features

### 📄 Multi-PDF Chat

* Upload multiple PDF documents
* Ask questions across all uploaded files
* Context-aware document retrieval
* Conversational question answering

### 🧠 Retrieval-Augmented Generation (RAG)

* Semantic search using FAISS
* BGE Embeddings (`BAAI/bge-small-en-v1.5`)
* Context retrieval before Gemini response generation

### 📚 Study Assistant

* PDF Summarization
* Study Plan Generation
* Important Topics Extraction
* Interview Question Generation
* Exam Notes Creation

### 📄 ATS Resume Analyzer

* ATS Score Estimation
* Resume Summary
* Technical Skills Detection
* Strengths & Weaknesses Analysis
* Missing Skills Identification
* Improvement Suggestions
* Project Evaluation

### 🎯 ATS Job Match

* Resume vs Job Description Comparison
* ATS Match Score
* Matching Skills Detection
* Missing Skills Analysis
* Recommended Certifications
* Interview Preparation Tips

### 🎤 Voice Interview Simulator

* AI-generated Interview Questions
* Text-to-Speech Support
* Voice-based Mock Interview Experience
* Interview Evaluation Framework

### 📥 Download Reports

* Download AI-generated analysis reports
* Save summaries and study notes

---

## 🏗️ Architecture

User Uploads PDFs
↓
PDF Processing (PyMuPDF)
↓
Chunking
↓
Embeddings (Sentence Transformers)
↓
FAISS Vector Database
↓
Relevant Context Retrieval
↓
Gemini AI
↓
Final Response

---

## 🛠️ Tech Stack

### Frontend

* Streamlit

### Backend

* Python

### AI & NLP

* Google Gemini AI
* Retrieval-Augmented Generation (RAG)
* Sentence Transformers
* Prompt Engineering

### Vector Search

* FAISS
* BGE Embeddings

### Document Processing

* PyMuPDF (fitz)

### Voice Features

* gTTS
* Streamlit Mic Recorder

### Deployment

* Streamlit Cloud
* GitHub

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/Tejaswimadastu/T-ChatBot-AI.git
cd T-ChatBot-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
```

Run the application:

```bash
streamlit run app.py
```

---

## 📊 Key Capabilities

* Multi-PDF Semantic Search
* Resume Analysis
* ATS Scoring
* Resume Job Matching
* Study Plan Generation
* Interview Preparation
* Voice-Based Interaction
* AI-Powered Learning Assistant

---

## 🎯 Future Enhancements

* PDF Quiz Generator
* Flashcard Generator
* PDF Export (PDF/DOCX)
* Interview Performance Dashboard
* Resume Heatmap Visualization
* Career Roadmap Generator
* AI Career Coach
* Professional Resume Photo Generator
* Analytics Dashboard

---

## 👨‍💻 Author

**Tejaswi Madastu**

Computer Science & Engineering Student

GitHub:
https://github.com/Tejaswimadastu

---

## ⭐ If you like this project

Give it a star on GitHub and support the project!
