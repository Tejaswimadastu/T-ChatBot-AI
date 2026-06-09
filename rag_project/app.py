import os
import streamlit as st
import google.generativeai as genai

from dotenv import load_dotenv
from rag import create_rag, ask_question
from interview import text_to_speech
from streamlit_mic_recorder import mic_recorder



# --------------------------
# Page Config
# --------------------------

st.set_page_config(
    page_title="Multi PDF Chatbot",
    page_icon="🤖",
    layout="wide"
)

# --------------------------
# Load API Key
# --------------------------

from dotenv import load_dotenv

load_dotenv()

try:
    api_key = st.secrets["GEMINI_API_KEY"]
except:
    api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("Gemini API Key not found")
    st.stop()

genai.configure(
    api_key=api_key
)

gemini_model = genai.GenerativeModel(
    "gemini-2.5-flash"
)

# --------------------------
# Session State
# --------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "chunks" not in st.session_state:
    st.session_state.chunks = None

if "index" not in st.session_state:
    st.session_state.index = None

if "loaded_files" not in st.session_state:
    st.session_state.loaded_files = []

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

# --------------------------
# UI
# --------------------------

st.title(
    "🤖 T-Chatbot AI"
)
col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Loaded PDFs",
        len(st.session_state.loaded_files)
    )

with col2:
    st.metric(
        "Chat Messages",
        len(st.session_state.messages)
    )

# --------------------------
# Sidebar
# --------------------------

st.sidebar.title(
    "AI Actions"
)

summary_btn = st.sidebar.button(
    "📄 Summarize PDFs"
)

study_plan_btn = st.sidebar.button(
    "📚 Generate Study Plan"
)

topics_btn = st.sidebar.button(
    "🎯 Important Topics"
)

interview_btn = st.sidebar.button(
    "❓ Interview Questions"
)
resume_btn = st.sidebar.button(
    "📄 Resume Analysis"
)
job_match_btn = st.sidebar.button(
    "🎯 ATS Job Match"
)
voice_interview_btn = st.sidebar.button(
    "🎤 Mock Interview"
)
st.sidebar.markdown("---")

st.sidebar.subheader(
    "📥 Download"
)
st.sidebar.write(
    "Answer Length:",
    len(st.session_state.last_answer)
)

if st.session_state.last_answer:

    st.sidebar.download_button(
        label="📄 Download Last Answer",
        data=st.session_state.last_answer,
        file_name="analysis_report.txt",
        mime="text/plain"
    )
if "interview_question" not in st.session_state:
    st.session_state.interview_question = ""

if "interview_score" not in st.session_state:
    st.session_state.interview_score = []
# --------------------------
# Clear Chat
# --------------------------

if st.button(
    "🗑️ Clear Chat"
):
    st.session_state.messages = []
    st.rerun()

# --------------------------
# Upload PDFs
# --------------------------

uploaded_files = st.file_uploader(
    "Upload PDFs",
    type="pdf",
    accept_multiple_files=True
)
job_description = st.text_area(
    "Paste Job Description (Optional)",
    height=200
)

# --------------------------
# Process PDFs
# --------------------------

if uploaded_files:

    current_files = sorted(
        [
            file.name
            for file in uploaded_files
        ]
    )

    if (
        st.session_state.loaded_files
        != current_files
    ):

        st.session_state.messages = []

        pdf_paths = []

        for uploaded_file in uploaded_files:

            with open(
                uploaded_file.name,
                "wb"
            ) as f:

                f.write(
                    uploaded_file.getbuffer()
                )

            pdf_paths.append(
                uploaded_file.name
            )

        with st.spinner(
            "Processing PDFs..."
        ):

            chunks, index = create_rag(
                pdf_paths
            )

            st.session_state.chunks = chunks
            st.session_state.index = index

            st.session_state.loaded_files = (
                current_files
            )

        st.success(
            f"{len(uploaded_files)} PDFs loaded successfully!"
        )

# --------------------------
# Show Uploaded PDFs
# --------------------------

if st.session_state.loaded_files:

    with st.expander(
        "📚 Loaded PDFs"
    ):

        for file_name in st.session_state.loaded_files:

            st.write(
                f"• {file_name}"
            )
# --------------------------
# Display Chat History
# --------------------------

for msg in st.session_state.messages:

    with st.chat_message(
        msg["role"]
    ):

        st.write(
            msg["content"]
        )

        if (
            msg["role"] == "assistant"
            and "sources" in msg
        ):

            with st.expander(
                "📄 Sources"
            ):

                for source in msg["sources"]:

                    st.markdown(
                        f"**PDF:** {source['pdf']}"
                    )

                    st.write(
                        source["text"]
                    )

                    st.divider()

# --------------------------
# Sidebar Actions
# --------------------------

predefined_question = None

if summary_btn:

    predefined_question = (
        "Summarize all uploaded PDFs"
    )

elif study_plan_btn:

    predefined_question = (
        "Generate a complete study plan from all uploaded PDFs"
    )

elif topics_btn:

    predefined_question = (
        "List all important topics from all uploaded PDFs"
    )

elif interview_btn:

    predefined_question = (
        "Generate important interview questions from all uploaded PDFs"
    )
elif resume_btn:

    predefined_question = (
        "Analyze this resume and provide ATS score, strengths, weaknesses, missing skills, improvement suggestions, and interview questions"
    )
elif job_match_btn:

    if not job_description.strip():

        st.warning(
            "Please paste a Job Description first."
        )

    else:

        predefined_question = f"""
Analyze this resume against the following job description.

Job Description:
{job_description}

Provide:

1. ATS Match Score (%)
2. Matching Skills
3. Missing Skills
4. Resume Improvements
5. Recommended Certifications
6. Interview Preparation Tips
"""
elif voice_interview_btn:

    predefined_question = """
Generate one technical interview question
from the uploaded resume.
"""

# --------------------------
# Chat Input
# --------------------------

if st.session_state.index:

    user_question = st.chat_input(
        "Ask anything about the uploaded PDFs..."
    )

    question = (
        predefined_question
        if predefined_question
        else user_question
    )

    if question:

        # Save User Message

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )

        with st.chat_message(
            "user"
        ):
            st.write(
                question
            )

        # Generate Answer

        with st.spinner(
            "Thinking..."
        ):

            chat_history = ""

            for msg in st.session_state.messages[-6:]:

                chat_history += (
                    f"{msg['role']}: "
                    f"{msg['content']}\n"
                )

            answer, sources = ask_question(
                question,
                st.session_state.chunks,
                st.session_state.index,
                gemini_model,
                chat_history
            )
            st.session_state.last_answer = answer

        # Save Assistant Message

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources
            }
        )

        # Display Assistant Message

        

        # Display Assistant Message

        with st.chat_message(
            "assistant"
        ):

            st.write(
                answer
            )

            if voice_interview_btn:

                st.subheader(
                    "🎤 AI Voice Interview"
                )

                try:

                    audio_file = text_to_speech(
                        answer
                    )

                    with open(
                        audio_file,
                        "rb"
                    ) as audio:

                        st.audio(
                            audio.read(),
                            format="audio/mp3"
                        )

                except Exception as e:

                    st.error(
                        f"Voice Error: {e}"
                    )

                audio = mic_recorder(
                    start_prompt="🎙 Start Recording",
                    stop_prompt="⏹ Stop Recording",
                    key="voice_interview"
                )

                if audio:

                    st.success(
                        "Answer Recorded Successfully!"
                    )

            with st.expander(
                "📄 Sources"
            ):

                for source in sources:

                    st.markdown(
                        f"**PDF:** {source['pdf']}"
                    )

                    st.write(
                        source["text"]
                    )

                    st.divider()