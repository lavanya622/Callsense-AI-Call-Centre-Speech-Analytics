
import streamlit as st
import pandas as pd
import whisper
import torch
import re
import os
import tempfile

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

# =========================================
# PAGE CONFIG
# =========================================

st.set_page_config(
    page_title="CallSense | Speech Analytics",
    page_icon="🎧",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================
# CUSTOM CSS
# =========================================

st.markdown("""
<style>
.stApp {
    background: #0b1120;
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: #111827;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}
.hero {
    background: linear-gradient(120deg,#172554,#312e81);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #3730a3;
    margin-bottom: 25px;
}
.hero h1 {
    color: white;
    font-size: 34px;
    margin-bottom: 5px;
}
.hero p {
    color: #c7d2fe;
    font-size: 15px;
}
.metric-card {
    background: #172033;
    border: 1px solid #29364d;
    padding: 20px;
    border-radius: 14px;
    min-height: 115px;
}
.metric-label {
    color: #9ca3af;
    font-size: 13px;
}
.metric-value {
    color: white;
    font-size: 26px;
    font-weight: 700;
    margin-top: 8px;
}
.section-title {
    color: #f9fafb;
    font-size: 21px;
    font-weight: 700;
    margin-top: 15px;
    margin-bottom: 12px;
}
.result-card {
    background: #172033;
    border: 1px solid #29364d;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 12px;
}
.small-muted {
    color: #9ca3af;
    font-size: 13px;
}
div.stButton > button {
    background: #4f46e5;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #6366f1;
    color: white;
}
</style>
""", unsafe_allow_html=True)


# =========================================
# LOAD AI MODELS
# =========================================

@st.cache_resource
def load_models():

    device = 0 if torch.cuda.is_available() else -1

    # Sentiment model
    sentiment_model = pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        device=device
    )

    # Speech-to-text model
    whisper_model = whisper.load_model("base")

    # Text summarization model
    model_name = "sshleifer/distilbart-cnn-12-6"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    summary_model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    summary_device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    summary_model.to(summary_device)
    summary_model.eval()

    return (
        sentiment_model,
        whisper_model,
        tokenizer,
        summary_model,
        summary_device
    )


# =========================================
# TEXT PROCESSING
# =========================================

def clean_transcript(text):

    text = str(text)

    lines = text.splitlines()
    cleaned = []

    for line in lines:

        if "[Speaker System]" in line:
            continue

        line = re.sub(
            r"\[\d{2}:\d{2}:\d{2}\]:",
            "",
            line
        )

        if line.strip():
            cleaned.append(line.strip())

    return " ".join(cleaned)


# =========================================
# CUSTOMER ISSUE DETECTION
# =========================================

def detect_issue(text):

    text = str(text).lower()

    # Priority 1: Subscription cancellation
    if any(word in text for word in [
        "cancel subscription",
        "cancel my subscription",
        "cancellation",
        "unsubscribe"
    ]):
        return "Subscription Cancellation"

    # Priority 2: Warranty-related issue
    if any(word in text for word in [
        "warranty",
        "guarantee",
        "covered under warranty"
    ]) and any(word in text for word in [
        "broken",
        "repair",
        "damaged",
        "defective",
        "faulty",
        "not working",
        "refund",
        "replacement"
    ]):
        return "Warranty Claim"

    # Priority 3: Product repair
    if any(word in text for word in [
        "repair",
        "broken",
        "damaged",
        "defective",
        "faulty",
        "fix it",
        "not working"
    ]):
        return "Product Repair"

    # Priority 4: Refund or return
    if any(word in text for word in [
        "refund",
        "money back",
        "return the item",
        "return this",
        "replacement",
        "exchange"
    ]):
        return "Refund / Return"

    # Priority 5: Delivery or order issue
    if any(word in text for word in [
        "delivery",
        "wrong order",
        "missing item",
        "late order",
        "shipment",
        "tracking number",
        "not received",
        "did not receive"
    ]):
        return "Delivery / Order Issue"

    # Priority 6: Payment or billing
    if any(word in text for word in [
        "payment",
        "charged",
        "billing",
        "transaction",
        "invoice",
        "double charge"
    ]):
        return "Payment / Billing Issue"

    # Priority 7: Technical issue
    if any(word in text for word in [
        "technical error",
        "application error",
        "app not working",
        "system error",
        "technical problem",
        "software issue"
    ]):
        return "Technical Issue"

    # Priority 8: Ride pass
    if any(word in text for word in [
        "ride pass",
        "ridepass",
        "activation",
        "expired"
    ]):
        return "Ride Pass / Activation Issue"

    # Priority 9: Gift card
    if "gift card" in text:
        return "Gift Card Purchase"

    # Priority 10: Account support
    if any(word in text for word in [
        "account",
        "login",
        "password",
        "sign in",
        "pin code"
    ]):
        return "Account Support"

    return "General Inquiry"


# =========================================
# SUMMARY GENERATION
# =========================================

def generate_summary(text, tokenizer, model, device):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    ).to(device)

    with torch.no_grad():

        output = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=100,
            min_length=20,
            num_beams=4,
            early_stopping=True
        )

    summary = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return summary


# =========================================
# HEADER
# =========================================

st.markdown("""
<div class="hero">
    <h1>🎧 CallSense AI</h1>
    <p>Intelligent Call Centre Speech Analytics Platform</p>
    <p>
        Analyze customer conversations •
        Detect sentiment •
        Identify issues •
        Generate summaries
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================
# SIDEBAR
# =========================================

st.sidebar.title("🎧 CallSense AI")

st.sidebar.caption(
    "Speech Analytics Platform"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze New Call",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Python, Whisper, RoBERTa and DistilBART"
)


# =========================================
# DASHBOARD PAGE
# =========================================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">📊 Analytics Overview</div>',
        unsafe_allow_html=True
    )

    sentiment_file = "call_centre_sentiment_results.csv"
    issue_file = "customer_issue_results.csv"
    summary_file = "call_centre_summarization_results.csv"

    # Load sentiment results
    if os.path.exists(sentiment_file):

        sentiment_df = pd.read_csv(sentiment_file)

        total_calls = len(sentiment_df)

        sentiment_column = next(
            (
                c for c in sentiment_df.columns
                if "sentiment" in c.lower()
            ),
            None
        )

        if sentiment_column:

            sentiment_counts = (
                sentiment_df[sentiment_column]
                .astype(str)
                .str.lower()
                .value_counts()
            )

            positive = int(
                sentiment_counts.get("positive", 0)
            )

            negative = int(
                sentiment_counts.get("negative", 0)
            )

            neutral = int(
                sentiment_counts.get("neutral", 0)
            )

        else:
            positive = negative = neutral = 0

    else:

        total_calls = 0
        positive = 0
        negative = 0
        neutral = 0

        sentiment_df = pd.DataFrame()

    # Load issue results
    issue_df = (
        pd.read_csv(issue_file)
        if os.path.exists(issue_file)
        else pd.DataFrame()
    )

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)

    metrics = [
        ("Total Calls", total_calls, "📞"),
        ("Positive Calls", positive, "😊"),
        ("Negative Calls", negative, "⚠️"),
        ("Neutral Calls", neutral, "😐")
    ]

    for col, (label, value, emoji) in zip(
        [col1, col2, col3, col4],
        metrics
    ):

        with col:

            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">
                    {emoji} {label}
                </div>
                <div class="metric-value">
                    {value}
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Sentiment chart
    st.markdown(
        '<div class="section-title">📈 Sentiment Distribution</div>',
        unsafe_allow_html=True
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        if total_calls > 0:

            sentiment_chart = pd.DataFrame({
                "Sentiment": [
                    "Positive",
                    "Negative",
                    "Neutral"
                ],
                "Calls": [
                    positive,
                    negative,
                    neutral
                ]
            })

            st.bar_chart(
                sentiment_chart.set_index("Sentiment")
            )

        else:

            st.info(
                "Sentiment results are not available yet."
            )

    # Issue chart
    with chart_col2:

        if not issue_df.empty:

            issue_column = next(
                (
                    c for c in issue_df.columns
                    if "issue" in c.lower()
                ),
                None
            )

            if issue_column:

                issue_counts = (
                    issue_df[issue_column]
                    .astype(str)
                    .value_counts()
                )

                st.bar_chart(issue_counts)

            else:

                st.info(
                    "Issue category column not found."
                )

        else:

            st.info(
                "Issue results are not available yet."
            )

    # Dataset preview
    st.markdown(
        '<div class="section-title">📋 Dataset Preview</div>',
        unsafe_allow_html=True
    )

    if not sentiment_df.empty:

        st.dataframe(
            sentiment_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning(
            "No existing dataset results found. "
            "Analyze a new call to begin."
        )


# =========================================
# ANALYZE NEW CALL PAGE
# =========================================

elif page == "Analyze New Call":

    st.markdown(
        '<div class="section-title">🎙️ Upload Customer Call</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload an audio recording to automatically "
        "transcribe and analyze the conversation."
    )

    uploaded_file = st.file_uploader(
        "Choose audio recording",
        type=[
            "mp3",
            "wav",
            "m4a",
            "ogg",
            "flac"
        ]
    )

    if uploaded_file:

        st.audio(uploaded_file.getvalue())

        if st.button(
            "🚀 Analyze Customer Call",
            type="primary"
        ):

            audio_path = None

            try:

                # Save audio with a unique temporary filename
                suffix = os.path.splitext(
                    uploaded_file.name
                )[1]

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=suffix
                ) as temp_audio:

                    temp_audio.write(
                        uploaded_file.getbuffer()
                    )

                    audio_path = temp_audio.name

                # Load models
                with st.spinner(
                    "Loading AI models..."
                ):

                    (
                        sentiment_model,
                        whisper_model,
                        tokenizer,
                        summary_model,
                        summary_device
                    ) = load_models()

                # =================================
                # SPEECH TRANSCRIPTION
                # =================================

                st.markdown(
                    '<div class="section-title">1. Speech Transcription</div>',
                    unsafe_allow_html=True
                )

                with st.spinner(
                    "Converting speech into text..."
                ):

                    transcription = whisper_model.transcribe(
                        audio_path,
                        fp16=torch.cuda.is_available()
                    )

                transcript = transcription["text"].strip()

                if not transcript:

                    st.error(
                        "No speech detected in this recording."
                    )

                    st.stop()

                cleaned_text = clean_transcript(
                    transcript
                )

                st.text_area(
                    "Transcribed Conversation",
                    transcript,
                    height=200
                )

                # =================================
                # SENTIMENT ANALYSIS
                # =================================

                st.markdown(
                    '<div class="section-title">2. Sentiment Analysis</div>',
                    unsafe_allow_html=True
                )

                with st.spinner(
                    "Analyzing sentiment..."
                ):

                    sentiment_result = sentiment_model(
                        cleaned_text[:4000]
                    )[0]

                sentiment = (
                    sentiment_result["label"].title()
                )

                confidence = sentiment_result["score"]

                # =================================
                # CUSTOMER ISSUE DETECTION
                # =================================

                st.markdown(
                    '<div class="section-title">3. Customer Issue Detection</div>',
                    unsafe_allow_html=True
                )

                issue = detect_issue(
                    cleaned_text
                )

                # =================================
                # CALL SUMMARY
                # =================================

                st.markdown(
                    '<div class="section-title">4. AI Call Summary</div>',
                    unsafe_allow_html=True
                )

                with st.spinner(
                    "Generating summary..."
                ):

                    summary = generate_summary(
                        cleaned_text,
                        tokenizer,
                        summary_model,
                        summary_device
                    )

                # =================================
                # FINAL RESULTS
                # =================================

                st.divider()

                st.markdown(
                    '<div class="section-title">📊 Final Analysis Report</div>',
                    unsafe_allow_html=True
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Sentiment",
                    sentiment
                )

                c2.metric(
                    "Confidence",
                    f"{confidence * 100:.1f}%"
                )

                c3.metric(
                    "Customer Issue",
                    issue
                )

                # Display summary safely as Streamlit text
                st.markdown(
                    '<div class="section-title">📝 Call Summary</div>',
                    unsafe_allow_html=True
                )

                st.info(summary)

                # =================================
                # DOWNLOAD REPORT
                # =================================

                report = pd.DataFrame([{
                    "Audio_File": uploaded_file.name,
                    "Transcription": transcript,
                    "Sentiment": sentiment,
                    "Confidence": confidence,
                    "Customer_Issue": issue,
                    "Generated_Summary": summary
                }])

                st.download_button(
                    "⬇️ Download Analysis Report",

                    data=report.to_csv(
                        index=False
                    ).encode("utf-8-sig"),

                    file_name="CallSense_Analysis_Report.csv",

                    mime="text/csv"
                )

                st.success(
                    "Call analysis completed!"
                )

                st.caption(
                    "Note: Sentiment and issue detection are "
                    "automated predictions. Please review results "
                    "before making business decisions."
                )

            except Exception as e:

                st.error(
                    f"Error during analysis: {e}"
                )

            finally:

                if (
                    audio_path is not None
                    and os.path.exists(audio_path)
                ):

                    os.remove(audio_path)


# =========================================
# ABOUT PROJECT PAGE
# =========================================

elif page == "About Project":

    st.markdown(
        '<div class="section-title">ℹ️ About CallSense AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    CallSense AI is a Deep Learning based Call Centre Speech
    Analytics application designed to analyze customer support
    conversations automatically.
    """)

    st.subheader("Technologies Used")

    technologies = pd.DataFrame({

        "Technology": [
            "Python",
            "OpenAI Whisper",
            "RoBERTa",
            "DistilBART",
            "PyTorch",
            "Streamlit",
            "Pandas"
        ],

        "Purpose": [
            "Application development",
            "Speech-to-text transcription",
            "Sentiment analysis",
            "Text summarization",
            "Deep learning framework",
            "Interactive dashboard",
            "Data processing"
        ]

    })

    st.table(technologies)

    st.subheader("Main Features")

    st.markdown("""
    - Audio recording upload
    - Automatic speech transcription
    - Customer sentiment analysis
    - Customer issue identification
    - AI-generated call summaries
    - Downloadable call analysis reports
    """)

    st.subheader("Project Workflow")

    st.markdown("""
    1. Upload a customer call recording.
    2. Whisper converts speech into text.
    3. RoBERTa predicts conversation sentiment.
    4. Rule-based logic identifies the customer issue.
    5. DistilBART generates a call summary.
    6. Download the final analysis report.
    """)

    st.caption(
        "CallSense AI is a portfolio prototype. "
        "Predictions should be validated using a larger "
        "labelled dataset before production use."
    )
