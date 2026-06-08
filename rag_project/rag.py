import fitz
import faiss
import numpy as np
import time

from sentence_transformers import SentenceTransformer

# ---------------------------------
# Load Embedding Model
# ---------------------------------

model = SentenceTransformer(
    "BAAI/bge-small-en-v1.5"
)

# ---------------------------------
# Create RAG Index
# ---------------------------------

def create_rag(pdf_paths):

    all_chunks = []

    for pdf_path in pdf_paths:

        doc = fitz.open(pdf_path)

        text = ""

        for page in doc:
            text += page.get_text()

        paragraphs = [
            p.strip()
            for p in text.split("\n")
            if p.strip()
        ]

        chunk_size = 5
        overlap = 2

        for i in range(
            0,
            len(paragraphs),
            chunk_size - overlap
        ):

            chunk_text = "\n".join(
                paragraphs[i:i + chunk_size]
            )

            all_chunks.append(
                {
                    "text": chunk_text,
                    "source": pdf_path
                }
            )

    print(
        f"Total Chunks: {len(all_chunks)}"
    )

    embeddings = model.encode(
        [chunk["text"] for chunk in all_chunks],
        normalize_embeddings=True
    )

    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(
        embeddings.shape[1]
    )

    index.add(embeddings)

    return all_chunks, index


# ---------------------------------
# Ask Question
# ---------------------------------

def ask_question(
    question,
    chunks,
    index,
    gemini_model,
    chat_history=""
):

    question_lower = question.lower()

    document_level_queries = [
        "summary",
        "summarize",
        "study plan",
        "all topics",
        "topics covered",
        "important topics",
        "interview questions",
        "key concepts",
        "main concepts",
        "resume",
        "ats",
        "strengths",
        "weaknesses",
        "skills",
        "missing skills",
        "improvements",
        "career roadmap",
        "job roles",
        "resume analysis",
        "analyze resume",
        "project evaluation",
        "notes"
    ]

    # ---------------------------------
    # FULL DOCUMENT MODE
    # ---------------------------------

    if any(
        query in question_lower
        for query in document_level_queries
    ):

        context = "\n\n".join(
            [
                chunk["text"]
                for chunk in chunks
            ]
        )

        sources = chunks[:30]

    # ---------------------------------
    # RAG RETRIEVAL MODE
    # ---------------------------------

    else:

        retrieval_query = (
            "Represent this sentence for searching relevant passages: "
            + question
        )

        query_embedding = model.encode(
            [retrieval_query],
            normalize_embeddings=True
        )

        query_embedding = np.array(
            query_embedding,
            dtype=np.float32
        )

        k = min(
            10,
            len(chunks)
        )

        scores, indices = index.search(
            query_embedding,
            k
        )

        context = "\n\n".join(
            [
                chunks[i]["text"]
                for i in indices[0]
            ]
        )

        sources = [
            chunks[i]
            for i in indices[0]
        ]

    # ---------------------------------
    # PROMPT
    # ---------------------------------

    prompt = f"""
You are an intelligent AI assistant.

Use:
1. Conversation History
2. Document Context

Rules:

- Answer ONLY from the document context.
- Use conversation history for follow-up questions.
- Never invent information.
- Format answers clearly using headings and bullet points.
- Be detailed.

Resume Analysis Instructions:

If the uploaded document is a resume provide:

1. ATS Score (0-100 estimate)
2. Resume Summary
3. Skills Found
4. Technical Skills
5. Strengths
6. Weaknesses
7. Missing Skills
8. Suggested Improvements
9. Project Evaluation
10. Suitable Job Roles
11. Career Roadmap
12. Recommended Certifications
13. Salary Range For Fresher
14. Interview Questions

Document Tasks:

- Summary → Detailed Summary
- Study Plan → Day-wise Learning Plan
- Topics → List All Important Topics
- Notes → Exam Ready Notes
- Interview Questions → Generate Questions

If information is unavailable say:

"I could not find that information in the uploaded documents."

Conversation History:
{chat_history}

Document Context:
{context}

Current Question:
{question}

Answer:
"""

    try:

        time.sleep(2)

        response = gemini_model.generate_content(
            prompt
        )

        answer = response.text

    except Exception as e:

        answer = f"""
⚠️ Gemini API Limit Reached

Error:
{str(e)}

Please wait 15-30 seconds and try again.
"""

    # ---------------------------------
    # FORMAT SOURCES
    # ---------------------------------

    formatted_sources = []

    for source in sources:

        formatted_sources.append(
            {
                "pdf": source["source"],
                "text": source["text"]
            }
        )

    return answer, formatted_sources