# CallSense AI – Call Centre Speech Analytics

An AI-powered Call Centre Speech Analytics system that transforms customer service conversations into meaningful insights using Deep Learning, Natural Language Processing (NLP), and Speech Recognition.

CallSense AI helps analyze customer calls by converting audio into text, identifying customer sentiment, detecting the main customer issue, and generating concise call summaries through an interactive Streamlit dashboard.

## Project Overview

Customer support centres handle large numbers of conversations every day. Manually listening to and reviewing every call can be time-consuming.

**CallSense AI** automates important parts of this process using AI and NLP techniques.

The application allows users to upload a customer call recording and automatically performs:

1. Speech-to-text transcription.
2. Customer sentiment analysis.
3. Customer issue detection.
4. Automatic call summarization.
5. Results visualization through a Streamlit dashboard.

The goal is to make customer conversations easier to understand and analyze.

## Key Features

### 1. Speech-to-Text Transcription
- Uses OpenAI Whisper for speech recognition.
- Converts uploaded customer call audio into text.
- Displays the generated transcription in the dashboard.

### 2. Sentiment Analysis
- Uses the CardiffNLP RoBERTa sentiment model.
- Identifies whether the customer conversation is Positive, Negative, or Neutral.
- Displays the sentiment confidence score.

### 3. Customer Issue Detection
- Uses rule-based NLP text analysis to identify the customer's main issue.
- Supports categories such as:
  - Product Repair
  - Warranty Claim
  - Refund / Return
  - Subscription Cancellation
  - Delivery / Order Issue
  - Payment / Billing Issue
  - Gift Card Purchase
  - Ride Pass / Activation Issue
  - Account Support
  - Technical Issue
  - General Inquiry

### 4. Automatic Call Summarization
- Uses the DistilBART CNN model.
- Generates a concise summary of the customer conversation.
- Helps reduce the time required to review lengthy transcripts.

### 5. Interactive Streamlit Dashboard
- Displays call analytics and key performance indicators.
- Provides sentiment and issue analysis visualizations.
- Allows users to upload and analyze new audio recordings.
- Supports downloading analysis results as a CSV file.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | NLP models |
| RoBERTa | Sentiment analysis |
| OpenAI Whisper | Speech-to-text |
| DistilBART | Text summarization |
| Streamlit | Interactive dashboard |
| FFmpeg | Audio processing support |

## AI Models

| Task | Model |
|---|---|
| Sentiment Analysis | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Speech Recognition | `base` Whisper model |
| Text Summarization | `sshleifer/distilbart-cnn-12-6` |

## Project Structure

```text
Call_Centre_Speech_Analytics/
│__ ScreenShorts\
     - Dashboard.png
     - Analyze_call.png
     - About.png
├── app.py
├── sentiment_analysis.py
├── call_summarization.py
├── issue_extraction.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    └── metainfo.csv
```

Generated result CSV files may also be created when the analysis scripts are executed.

## Dataset

The project uses a call-centre dataset containing customer conversation transcripts and call-related information.

The dataset includes fields such as:

- Call ID
- Company Name
- Category
- Device and Operating System
- Date of Call
- Customer City, State, and Country
- Total Call Duration
- Call Duration with Company
- Representative Waiting Time
- Transcription
- AI Summary

**Note:** The current dataset contains 5 call records. It is used as a small prototype dataset to demonstrate the workflow, not as large-scale production validation.

## Installation and Setup

Follow these steps to run CallSense AI on your local Windows machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/callsense-ai-call-centre-speech-analytics.git
```

### Step 2: Open the Project Folder

```bash
cd callsense-ai-call-centre-speech-analytics
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 6: Install FFmpeg

FFmpeg is required for audio processing with Whisper.

On Windows, you can install it using:

```powershell
winget install Gyan.FFmpeg
```

After installation, restart PowerShell and verify:

```powershell
ffmpeg -version
```

### Step 7: Run the Application

```bash
streamlit run app.py
```

The Streamlit application will open in your browser. If it does not open automatically, visit:

```text
http://localhost:8501
```

## How to Use the Application

1. Start the Streamlit application.
2. Open the Dashboard page to explore the available call analytics.
3. Navigate to the Analyze New Call page.
4. Upload a supported customer call audio recording.
5. The Whisper model generates the speech transcription.
6. The RoBERTa model predicts customer sentiment.
7. The issue detection module identifies the customer issue category.
8. The DistilBART model generates a short call summary.
9. Review the analysis results.
10. Download the results as a CSV file if required.

## Running Individual Analysis Scripts

Sentiment Analysis:

```bash
python sentiment_analysis.py
```

Call Summarization:

```bash
python call_summarization.py
```

Customer Issue Extraction:

```bash
python issue_extraction.py
```

The scripts use the dataset in the `data/` directory and generate their respective CSV result files.

## Project Workflow

```text
Customer Call Audio
        |
        v
   Audio Upload
        |
        v
 Whisper Transcription
        |
        v
  Generated Transcript
        |
        +-------------------+
        |                   |
        v                   v
 Sentiment Analysis   Issue Detection
   (RoBERTa)          (Rule-based NLP)
        |                   |
        +---------+---------+
                  |
                  v
          Call Summarization
             (DistilBART)
                  |
                  v
         Streamlit Dashboard
                  |
                  v
           CSV Results
```

## Applications

- Customer service quality analysis
- Customer feedback understanding
- Call-centre conversation monitoring
- Customer issue identification
- Automated call summarization
- Customer experience analysis

## Limitations

- The current prototype uses a small dataset of 5 call records.
- Sentiment predictions depend on transcription quality and model confidence.
- Speech recognition accuracy may vary depending on background noise, accents, and audio quality.
- Customer issue detection currently uses rule-based classification and may not correctly identify every complex issue.
- The system is a prototype and has not been validated for large-scale production use.

## Future Enhancements

- Train and evaluate models using a larger call-centre dataset.
- Improve customer issue classification using machine learning.
- Add speaker diarization to distinguish customer and representative conversations.
- Support multilingual speech recognition and sentiment analysis.
- Add advanced call quality and agent performance analytics.
- Improve model evaluation with suitable performance metrics.

## Author

Developed as a Deep Learning and NLP portfolio project.

**Project Name:** CallSense AI – Call Centre Speech Analytics

---

If you find this project useful, feel free to explore the repository and share your feedback.
