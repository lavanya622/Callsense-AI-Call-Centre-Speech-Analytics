
import pandas as pd
import torch
import re
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv(
    "data/metainfo.csv",
    sep=";",
    encoding="utf-8-sig",
    engine="python"
)

print("Dataset loaded:", df.shape)


# ==========================================
# 2. LOAD SUMMARIZATION MODEL
# ==========================================

model_name = "sshleifer/distilbart-cnn-12-6"

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)

print("Loading model...")
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model.to(device)
model.eval()

print("Using device:", device)


# ==========================================
# 3. CLEAN TRANSCRIPT
# ==========================================

def clean_transcript(text):

    text = str(text)

    lines = text.splitlines()

    conversation_lines = []

    conversation_started = False

    for line in lines:

        # Start from the first customer dialogue
        if "[Speaker 0]" in line:
            conversation_started = True

        if conversation_started:

            # Remove system messages
            if "[Speaker System]" in line:
                continue

            # Remove timestamps
            line = re.sub(
                r"\[\d{2}:\d{2}:\d{2}\]:",
                "",
                line
            )

            if line.strip():
                conversation_lines.append(line.strip())

    return " ".join(conversation_lines)


# ==========================================
# 4. SUMMARIZE CUSTOMER CALL
# ==========================================

def summarize_call(text):

    cleaned_text = clean_transcript(text)

    if not cleaned_text.strip():
        return "No customer conversation available"

    # Tokenize transcript
    inputs = tokenizer(
        cleaned_text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    ).to(device)

    # Generate summary
    with torch.no_grad():

        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=100,
            min_length=20,
            num_beams=4,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    return summary


# ==========================================
# 5. GENERATE SUMMARIES
# ==========================================

print("\nSummarizing customer conversations...")

df["Generated_Summary"] = df["Transcription"].apply(
    summarize_call
)


# ==========================================
# 6. DISPLAY SUMMARIES
# ==========================================

print("\n========== CALL SUMMARIZATION RESULTS ==========\n")

print(
    df[["call_id", "Generated_Summary"]].to_string(index=False)
)


# ==========================================
# 7. SAVE RESULTS
# ==========================================

output_file = "call_centre_summarization_results.csv"

df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig"
)

print("\n==========================================")
print("Call Summarization Completed!")
print("Results saved to:", output_file)
print("==========================================")
