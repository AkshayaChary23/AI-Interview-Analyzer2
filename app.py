from pathlib import Path

import av
import pandas as pd
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer, RTCConfiguration

from auth import valid_email, valid_password
from database import (
    init_db,
    create_user,
    login_user,
    save_interview_result,
    get_user_history,
)
from question_bank import get_languages, get_questions
from video_analysis import VideoAnalyzer
from audio_analysis import AudioAnalyzer
from scoring import combine_scores
from pdf_report import generate_pdf_report


st.set_page_config(page_title="AI Interview Analyzer", layout="wide")
init_db()

RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

CUSTOM_CSS = """
<style>
[data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top left, #1e1b4b 0%, #0b1020 45%, #020617 100%);
}
.block-container {
    padding-top: 1.2rem;
    padding-bottom: 2rem;
}
.main-title {
    font-size: 2.4rem;
    font-weight: 800;
    color: #f8fafc;
    text-align: center;
    margin-bottom: 0.5rem;
}
.subtitle {
    text-align: center;
    color: #cbd5e1;
    margin-bottom: 1.5rem;
}
.glass {
    background: rgba(17, 24, 39, 0.72);
    border: 1px solid rgba(124, 58, 237, 0.35);
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 0 30px rgba(124, 58, 237, 0.12);
}
.score-box {
    background: linear-gradient(135deg, rgba(124,58,237,0.25), rgba(37,99,235,0.18));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 16px;
    text-align: center;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


class InterviewSessionState:
    @staticmethod
    def init():
        defaults = {
            "logged_in": False,
            "user_name": "",
            "user_email": "",
            "page": "login",
            "selected_language": "Java",
            "question_count": 5,
            "questions": [],
            "current_index": 0,
            "interview_started": False,
            "interview_finished": False,
            "question_results": [],
            "current_transcript": "",
            "final_summary": None,
        }
        for key, value in defaults.items():
            if key not in st.session_state:
                st.session_state[key] = value


InterviewSessionState.init()


class AVProcessor:
    def __init__(self):
        self.video_analyzer = VideoAnalyzer()
        self.latest_metrics = {}

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        processed, metrics = self.video_analyzer.analyze_frame(img)
        self.latest_metrics = metrics.copy()
        return av.VideoFrame.from_ndarray(processed, format="bgr24")

    def get_latest_metrics(self):
        return self.latest_metrics.copy()

    def get_video_summary(self):
        return self.video_analyzer.get_summary()


if "processor_ref" not in st.session_state:
    st.session_state.processor_ref = None


def logout():
    for key in [
        "logged_in", "user_name", "user_email", "page", "selected_language",
        "question_count", "questions", "current_index", "interview_started",
        "interview_finished", "question_results", "current_transcript",
        "final_summary"
    ]:
        if key in st.session_state:
            del st.session_state[key]
    if "processor_ref" in st.session_state:
        del st.session_state["processor_ref"]
    InterviewSessionState.init()
    st.rerun()


@st.cache_data(show_spinner=False)
def build_history_df(rows):
    return pd.DataFrame(
        rows,
        columns=[
            "Language", "Question Count", "Overall Score", "Confidence Score",
            "Communication Score", "Technical Score", "Eye Contact Score", "Date"
        ],
    )


def render_header():
    st.markdown('<div class="main-title">AI-Based Real-Time Interview Analyzer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Practice interviews with live video and audio analysis, technical relevance scoring, and final feedback.</div>',
        unsafe_allow_html=True,
    )


def render_login_page():
    render_header()
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Create Account")
        name = st.text_input("Full Name", key="signup_name")
        email = st.text_input("Email", key="signup_email")
        password = st.text_input("Password", type="password", key="signup_password")
        if st.button("Sign Up", use_container_width=True):
            if not name.strip():
                st.error("Enter your name")
            elif not valid_email(email):
                st.error("Enter a valid email")
            elif not valid_password(password):
                st.error("Password must be at least 6 characters")
            else:
                ok, msg = create_user(name.strip(), email.strip(), password)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Login")
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login", use_container_width=True):
            ok, user = login_user(email.strip(), password)
            if ok:
                st.session_state.logged_in = True
                st.session_state.user_name = user["name"]
                st.session_state.user_email = user["email"]
                st.session_state.page = "dashboard"
                st.rerun()
            else:
                st.error("Invalid email or password")
        st.markdown('</div>', unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.success(f"Logged in as: {st.session_state.user_name}")
        st.write(st.session_state.user_email)
        if st.button("Logout", use_container_width=True):
            logout()


def render_dashboard():
    render_sidebar()
    render_header()

    left, right = st.columns([1.1, 0.9])

    with left:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Interview Setup")
        language = st.selectbox("Select Programming Language", get_languages(), key="lang_box")
        count = st.slider("Number of Questions", min_value=1, max_value=20, value=5)

        st.session_state.selected_language = language
        st.session_state.question_count = count

        if st.button("Prepare Interview", use_container_width=True):
            st.session_state.questions = get_questions(language, count)
            st.session_state.current_index = 0
            st.session_state.interview_started = False
            st.session_state.interview_finished = False
            st.session_state.question_results = []
            st.session_state.current_transcript = ""
            st.session_state.final_summary = None
            st.success("Interview prepared. Click Start Interview below.")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Past Interview History")
        rows = get_user_history(st.session_state.user_email)
        if rows:
            st.dataframe(build_history_df(rows), use_container_width=True)
        else:
            st.info("No interview history yet.")
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Project Features")
        st.markdown(
            """
- Language-based interview questions
- Webcam behavior analysis
- Speech transcript input and analysis
- Eye contact and face-centered scoring
- Smile and head-stability tracking
- Technical relevance scoring
- Communication and filler-word analysis
- Final feedback + PDF report
            """
        )
        if st.button("Start Interview", use_container_width=True):
            if not st.session_state.questions:
                st.error("Please click Prepare Interview first")
            else:
                st.session_state.page = "interview"
                st.session_state.interview_started = True
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)


def render_interview_page():
    render_sidebar()
    render_header()

    questions = st.session_state.questions
    idx = st.session_state.current_index

    if idx >= len(questions):
        st.session_state.page = "results"
        st.session_state.interview_finished = True
        st.rerun()

    current_question = questions[idx]

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader(f"Question {idx + 1} of {len(questions)}")
    st.info(current_question["question"])
    st.caption(f"Selected language: {st.session_state.selected_language}")
    st.markdown('</div>', unsafe_allow_html=True)

    webrtc_ctx = webrtc_streamer(
        key="interview-stream",
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=RTC_CONFIGURATION,
        video_processor_factory=AVProcessor,
        media_stream_constraints={"video": True, "audio": True},
        async_processing=True,
    )

    if webrtc_ctx.video_processor:
        st.session_state.processor_ref = webrtc_ctx.video_processor

    c1, c2 = st.columns([1, 1])

    with c1:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Answer Input")
        st.write(
            "This stable version lets you speak and also paste/type the recognized answer here for analysis."
        )
        transcript = st.text_area(
            "Paste or type the spoken answer transcript here",
            value=st.session_state.current_transcript,
            height=220,
        )
        st.session_state.current_transcript = transcript
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Live Visual Metrics")
        if st.session_state.processor_ref is not None:
            metrics = st.session_state.processor_ref.get_latest_metrics()
            if metrics:
                st.metric("Eye Contact", f"{metrics.get('eye_contact', 0):.1f}")
                st.metric("Face Centered", f"{metrics.get('face_centered', 0):.1f}")
                st.metric("Smile", f"{metrics.get('smile', 0):.1f}")
                st.metric("Head Stability", f"{metrics.get('head_stability', 0):.1f}")
            else:
                st.info("Start the webcam and microphone permissions in the browser.")
        else:
            st.info("Waiting for webcam stream...")
        st.markdown('</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("Submit This Answer", use_container_width=True):
            audio_analyzer = AudioAnalyzer()
            audio_analyzer.add_text(st.session_state.current_transcript)
            audio_summary = audio_analyzer.analyze_answer(current_question)

            if st.session_state.processor_ref is not None:
                video_summary = st.session_state.processor_ref.get_video_summary()
            else:
                video_summary = {
                    "eye_contact_score": 0,
                    "face_centered_score": 0,
                    "visual_confidence_score": 0,
                }

            combined = combine_scores(video_summary, audio_summary)
            result = {
                "question": current_question["question"],
                "transcript": audio_summary["transcript"],
                "keyword_score": audio_summary["keyword_score"],
                "relevance_score": audio_summary["relevance_score"],
                "technical_score": combined["technical_score"],
                "communication_score": combined["communication_score"],
                "confidence_score": combined["confidence_score"],
                "eye_contact_score": combined["eye_contact_score"],
                "face_centered_score": combined["face_centered_score"],
                "overall_score": combined["overall_score"],
                "word_count": audio_summary["word_count"],
                "filler_detail": audio_summary["filler_detail"],
            }
            st.session_state.question_results.append(result)
            st.session_state.current_transcript = ""
            st.success("Answer submitted successfully")

    with col2:
        if st.button("Next Question", use_container_width=True):
            if len(st.session_state.question_results) < idx + 1:
                st.warning("Please submit the current answer first")
            else:
                st.session_state.current_index += 1
                st.rerun()

    with col3:
        if st.button("Finish Interview", use_container_width=True):
            st.session_state.page = "results"
            st.session_state.interview_finished = True
            st.rerun()


def compute_final_summary():
    results = st.session_state.question_results
    if not results:
        return {
            "overall_score": 0,
            "technical_score": 0,
            "communication_score": 0,
            "confidence_score": 0,
            "eye_contact_score": 0,
            "face_centered_score": 0,
            "band": "Needs Improvement",
            "strengths": [],
            "improvements": ["No answers were submitted"],
        }

    df = pd.DataFrame(results)
    overall = round(df["overall_score"].mean(), 2)
    technical = round(df["technical_score"].mean(), 2)
    communication = round(df["communication_score"].mean(), 2)
    confidence = round(df["confidence_score"].mean(), 2)
    eye_contact = round(df["eye_contact_score"].mean(), 2)
    face_centered = round(df["face_centered_score"].mean(), 2)

    fake_video = {
        "eye_contact_score": eye_contact,
        "face_centered_score": face_centered,
        "visual_confidence_score": confidence,
    }
    fake_audio = {
        "technical_score": technical,
        "communication_score": communication,
    }
    final_summary = combine_scores(fake_video, fake_audio)
    final_summary["overall_score"] = overall
    final_summary["technical_score"] = technical
    final_summary["communication_score"] = communication
    final_summary["confidence_score"] = confidence
    final_summary["eye_contact_score"] = eye_contact
    final_summary["face_centered_score"] = face_centered
    return final_summary


def render_results_page():
    render_sidebar()
    render_header()

    if st.session_state.final_summary is None:
        st.session_state.final_summary = compute_final_summary()
        fs = st.session_state.final_summary
        save_interview_result(
            st.session_state.user_email,
            st.session_state.selected_language,
            len(st.session_state.question_results),
            fs["overall_score"],
            fs["confidence_score"],
            fs["communication_score"],
            fs["technical_score"],
            fs["eye_contact_score"],
        )

    final_summary = st.session_state.final_summary

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Final Interview Report")
    a, b, c = st.columns(3)
    d, e, f = st.columns(3)

    a.markdown(f'<div class="score-box"><h4>Overall</h4><h2>{final_summary["overall_score"]}</h2></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="score-box"><h4>Technical</h4><h2>{final_summary["technical_score"]}</h2></div>', unsafe_allow_html=True)
    c.markdown(f'<div class="score-box"><h4>Communication</h4><h2>{final_summary["communication_score"]}</h2></div>', unsafe_allow_html=True)
    d.markdown(f'<div class="score-box"><h4>Confidence</h4><h2>{final_summary["confidence_score"]}</h2></div>', unsafe_allow_html=True)
    e.markdown(f'<div class="score-box"><h4>Eye Contact</h4><h2>{final_summary["eye_contact_score"]}</h2></div>', unsafe_allow_html=True)
    f.markdown(f'<div class="score-box"><h4>Face Centered</h4><h2>{final_summary["face_centered_score"]}</h2></div>', unsafe_allow_html=True)

    st.success(f"Performance Band: {final_summary['band']}")
    st.markdown('</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Strengths")
        for item in final_summary["strengths"]:
            st.write(f"✅ {item}")
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass">', unsafe_allow_html=True)
        st.subheader("Areas to Improve")
        for item in final_summary["improvements"]:
            st.write(f"⚠️ {item}")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass">', unsafe_allow_html=True)
    st.subheader("Question-wise Results")
    if st.session_state.question_results:
        st.dataframe(pd.DataFrame(st.session_state.question_results), use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("Generate PDF Report", use_container_width=True):
        pdf_path = generate_pdf_report(
            st.session_state.user_name,
            st.session_state.selected_language,
            len(st.session_state.question_results),
            final_summary,
            st.session_state.question_results,
        )
        with open(pdf_path, "rb") as f:
            st.download_button(
                label="Download PDF Report",
                data=f,
                file_name=Path(pdf_path).name,
                mime="application/pdf",
            )

    if st.button("Start New Interview", use_container_width=True):
        st.session_state.page = "dashboard"
        st.session_state.questions = []
        st.session_state.current_index = 0
        st.session_state.interview_started = False
        st.session_state.interview_finished = False
        st.session_state.question_results = []
        st.session_state.current_transcript = ""
        st.session_state.final_summary = None
        st.rerun()


def main():
    page = st.session_state.page
    if not st.session_state.logged_in:
        render_login_page()
        return

    if page == "dashboard":
        render_dashboard()
    elif page == "interview":
        render_interview_page()
    elif page == "results":
        render_results_page()
    else:
        render_dashboard()


if __name__ == "__main__":
    main()
