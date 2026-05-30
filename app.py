# Import necessary libraries
import speech_recognition as sr
import pyttsx3  # Note: pyttsx3 is not used in the corrected web-functional code
from transformers import pipeline
from flask import Flask, render_template, request, jsonify, send_file
import threading
import time
import os
import json
from datetime import datetime
import uuid
import numpy as np
from scipy.io import wavfile
import io
import torch
from fpdf import FPDF
from flask_mail import Mail, Message

app = Flask(__name__)

# --- Mail Setup ---
# It's highly recommended to use environment variables for security
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = os.environ.get('MAIL_USERNAME', 'your_email@gmail.com')
app.config['MAIL_PASSWORD'] = os.environ.get('MAIL_APP_PASSWORD', 'your-app-password')
mail = Mail(app)

# --- Model and Recognizer Initialization ---
recognizer = sr.Recognizer()
# Choose GPU if available, else CPU
transformer_device = 0 if torch.cuda.is_available() else -1
summarizer = pipeline("text2text-generation", model="sshleifer/distilbart-cnn-12-6", device=transformer_device)
topic_classifier = pipeline(
    "zero-shot-classification",
    model="facebook/bart-large-mnli",
    device=transformer_device
)

# --- Global Dictionaries for State Management ---
recordings = {}  # Store active MeetingRecorder instances
session_data = {}  # Store completed session information and summaries


# --- Helper Functions (Moved from class) ---
def generate_mom(session):
    """Composes a Minutes of Meeting text from session data."""
    mom = f"Minutes of Meeting\nDate: {session['start_time']}\nDuration: {session['duration']}\nTopics: {', '.join(session['topics'])}\n\n"
    mom += "Executive Summary:\n" + session['summary'] + "\n\n"
    mom += "Key Discussion Points:\n"
    for i, seg in enumerate(session['segments']):
        mom += f"{i + 1}. {seg['summary']}\n"
    return mom


def create_pdf(mom_text):
    """Creates a PDF file in memory from the MoM text."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, mom_text)
    # Use 'latin-1' encoding for FPDF output
    mem_file = io.BytesIO(pdf.output(dest='S').encode('latin-1'))
    mem_file.seek(0)
    return mem_file


# --- Core Logic Class ---
class MeetingRecorder:
    def __init__(self, session_id):
        self.session_id = session_id
        self.is_recording = False
        self.segments = []
        self.current_segment = {"start_time": None, "text": "", "audio_data": []}
        self.summary = ""
        self.topics = []
        self.start_time = None
        self.sampling_rate = 16000  # Standard sampling rate for speech

    def start_recording(self):
        self.is_recording = True
        self.start_time = datetime.now()
        self.current_segment["start_time"] = self.start_time
        threading.Thread(target=self._record_audio, daemon=True).start()
        return {"status": "started", "session_id": self.session_id}

    def stop_recording(self):
        if not self.is_recording:
            return {"status": "not_recording"}
        self.is_recording = False

        # Force finalize the last segment so we don't lose the last sentence
        self._finalize_segment()

        full_text = " ".join([segment["text"] for segment in self.segments if segment["text"]])

        if full_text:
            self.summary = self._generate_summary(full_text)
            self.topics = self._identify_topics(full_text)
        else:
            self.summary = "No speech detected."
            self.topics = []

        session_data[self.session_id] = {
            "start_time": self.start_time.strftime("%Y-%m-%d %H:%M:%S"),
            "duration": str(datetime.now() - self.start_time),
            "segments": self.segments,
            "summary": self.summary,
            "topics": self.topics
        }
        return {
            "status": "stopped",
            "session_id": self.session_id,
            "summary": self.summary,
            "topics": self.topics
        }

    def _record_audio(self):
        with sr.Microphone(sample_rate=self.sampling_rate) as source:
            # 1. Increase noise adjustment time to 1 second
            recognizer.adjust_for_ambient_noise(source, duration=1)
            # 2. Set a dynamic threshold to help catch softer voices
            recognizer.dynamic_energy_threshold = True
            print(f"Recording session {self.session_id}... (Speak now)")

            while self.is_recording:
                try:
                    # 3. Print 'Listening' so you know when it's safe to speak
                    print("Listening...")
                    audio = recognizer.listen(source, timeout=5, phrase_time_limit=15)

                    audio_data = np.frombuffer(audio.get_raw_data(), dtype=np.int16)
                    self.current_segment["audio_data"].append(audio_data)

                    print("Processing audio...")  # Feedback that it heard you
                    text = recognizer.recognize_google(audio)
                    self.current_segment["text"] += text + " "
                    print(f"Recognized: {text}")

                    if len(self.current_segment["text"]) > 500:
                        self._finalize_segment()
                        self.current_segment = {"start_time": datetime.now(), "text": "", "audio_data": []}

                except sr.WaitTimeoutError:
                    continue  # Just listen again
                except sr.UnknownValueError:
                    print("Could not understand audio (too quiet or unclear).")
                except Exception as e:
                    print(f"An error occurred: {e}")
                    # Don't stop recording on minor errors, just try again
                    continue
                except sr.UnknownValueError:
                    print("Google Speech Recognition could not understand audio.")
                except Exception as e:
                    print(f"An error occurred during recording: {e}")
                    # In case of error, stop recording to prevent an infinite loop
                    self.is_recording = False

    def _finalize_segment(self):
        # Avoid creating empty segments
        if not self.current_segment.get("text"):
            return

        segment_text = self.current_segment["text"].strip()
        segment_summary = self._generate_summary(segment_text)

        self.segments.append({
            "start_time": self.current_segment["start_time"].strftime("%Y-%m-%d %H:%M:%S"),
            "text": segment_text,
            "summary": segment_summary,
            "audio_data": self.current_segment["audio_data"]
        })
        print(f"Segment finalized with summary: {segment_summary}")

    def _generate_summary(self, text):
        # Lowered limit from 40 to 10 so short tests still work
        if not text or len(text) < 10:
            return text
        try:
            # Adjusted min_length to be smaller for short sentences
            summary = summarizer(text, max_length=150, min_length=5, do_sample=False)
            return summary[0]["generated_text"]
        except Exception as e:
            print(f"Error generating summary: {e}")
            return text  # Return original text if summary fails

    def _identify_topics(self, text):
        try:
            candidate_labels = [
                "Project Management", "Software Development", "Marketing Strategy",
                "Financial Planning", "Quarterly Review", "Product Design",
                "Computer Science", "Mathematics", "Physics", "Biology",
                "Engineering", "Business"
            ]
            results = topic_classifier(text, candidate_labels, multi_label=True)
            return [label for label, score in zip(results["labels"], results["scores"]) if score > 0.5]
        except Exception as e:
            print(f"Error identifying topics: {e}")
            return []

    def get_audio_file(self, segment_index=None):
        try:
            if segment_index is not None and 0 <= segment_index < len(self.segments):
                segment = self.segments[segment_index]
                audio_data = np.concatenate(segment["audio_data"])
            else:  # Concatenate all audio from all segments
                all_audio_chunks = [chunk for segment in self.segments for chunk in segment["audio_data"]]
                if not all_audio_chunks:
                    return None
                audio_data = np.concatenate(all_audio_chunks)

            mem_file = io.BytesIO()
            wavfile.write(mem_file, self.sampling_rate, audio_data)
            mem_file.seek(0)
            return mem_file
        except Exception as e:
            print(f"Error creating audio file: {e}")
            return None


# --- Flask Routes ---
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/start_meeting", methods=["POST"])
def start_meeting():
    session_id = str(uuid.uuid4())
    recorder = MeetingRecorder(session_id)
    recordings[session_id] = recorder
    result = recorder.start_recording()
    return jsonify(result)


@app.route("/stop_meeting", methods=["POST"])
def stop_meeting():
    session_id = request.json.get("session_id")
    if session_id not in recordings:
        return jsonify({"error": "Session not found or already stopped"}), 404
    recorder = recordings[session_id]
    result = recorder.stop_recording()
    return jsonify(result)

@app.route("/list_sessions", methods=["GET"])
def list_sessions():
    sessions_list = [
        {
            "session_id": session_id,
            "start_time": data["start_time"],
            "duration": data["duration"],
            "topics": data["topics"],
            "summary_preview": data.get("summary", "")[:100] + "..."
        } for session_id, data in session_data.items()
    ]
    return jsonify({"sessions": sessions_list})


@app.route("/get_session_data", methods=["GET"])
def get_session_data_route():
    session_id = request.args.get("session_id")
    if session_id not in session_data:
        return jsonify({"error": "Session not found"}), 404

    session = session_data[session_id]
    # Return data safe for JSON (without raw audio)
    return jsonify({
        "session_id": session_id,
        "start_time": session["start_time"],
        "duration": session["duration"],
        "summary": session["summary"],
        "topics": session["topics"],
        "segments": [
            {k: v for k, v in seg.items() if k != 'audio_data'}
            for seg in session["segments"]
        ]
    })


# Add this new route to your Python file (app.py)

# Replace the old summarize_text function with this new one

@app.route("/summarize_text", methods=["POST"])
def summarize_text():
    """Summarize text provided in a POST request, handling long inputs by chunking."""
    data = request.get_json()
    if not data or "text" not in data:
        return jsonify({"error": "Invalid request"}), 400

    text_to_summarize = data.get("text", "")

    if not text_to_summarize.strip():
        return jsonify({"error": "No text provided"}), 400

    try:
        # Check if the text is long and needs chunking.
        # A token is roughly 4 characters, so we'll chunk based on character length for simplicity.
        # We'll use a chunk size of 900 characters to be safely under the 1024 token limit.
        max_chunk_length = 900
        if len(text_to_summarize) > max_chunk_length:
            # This is the new chunking logic
            print("Input text is long, chunking...")
            chunks = [text_to_summarize[i:i + max_chunk_length] for i in
                      range(0, len(text_to_summarize), max_chunk_length)]

            summaries = []
            for chunk in chunks:
                # Summarize each chunk individually
                chunk_summary = summarizer(chunk, max_length=100, min_length=20, do_sample=False)
                summaries.append(chunk_summary[0]["generated_text"])

            # Join the summaries of all chunks
            summary_text = " ".join(summaries)
        else:
            # This is the original logic for shorter texts
            print("Input text is short, processing directly.")
            summary = summarizer(text_to_summarize, max_length=150, min_length=5, do_sample=False)
            summary_text = summary[0]["generated_text"]

        return jsonify({"summary": summary_text})

    except Exception as e:
        print(f"Error during text summarization: {e}")
        return jsonify({"error": "Failed to generate summary."}), 500

@app.route('/minutes', methods=['GET', 'POST'])
def minutes_route():
    if request.method == "GET":
        session_id = request.args.get("session_id")
        fmt = request.args.get("format", "txt").lower()
    elif request.method == "POST":
        session_id = request.json.get("session_id")

    if session_id not in session_data:
        return jsonify({"error": "Session not found"}), 404

    session = session_data[session_id]
    mom_text = generate_mom(session)

    if request.method == "GET":
        if fmt == "pdf":
            pdf_file = create_pdf(mom_text)
            return send_file(pdf_file, mimetype="application/pdf", as_attachment=True,
                             download_name=f"minutes_{session_id}.pdf")
        else:
            return send_file(io.BytesIO(mom_text.encode('utf-8')), mimetype="text/plain", as_attachment=True,
                             download_name=f"minutes_{session_id}.txt")

    if request.method == "POST":
        emails = request.json.get("emails", [])
        if not emails or not isinstance(emails, list):
            return jsonify({"error": "A list of emails must be provided"}), 400

        pdf_file = create_pdf(mom_text)
        sent, failed = [], []
        for email in emails:
            try:
                msg = Message(
                    subject=f"Meeting Minutes: {session['start_time']}",
                    sender=app.config['MAIL_USERNAME'],
                    recipients=[email]
                )
                msg.body = "Please find the minutes of the meeting attached."
                pdf_file.seek(0)  # Rewind file pointer for each attachment
                msg.attach(f"minutes_{session_id}.pdf", "application/pdf", pdf_file.read())
                mail.send(msg)
                sent.append(email)
            except Exception as e:
                failed.append({"email": email, "error": str(e)})
        return jsonify({"sent": sent, "failed": failed})


@app.route("/get_audio", methods=["GET"])
def get_audio():
    session_id = request.args.get("session_id")
    segment_index_str = request.args.get("segment_index")

    if session_id not in recordings:
        return jsonify({"error": "Session not found"}), 404

    recorder = recordings[session_id]
    segment_index = int(segment_index_str) if segment_index_str and segment_index_str.isdigit() else None

    audio_file = recorder.get_audio_file(segment_index=segment_index)
    if audio_file is None:
        return jsonify({"error": "Failed to generate audio file or no audio data available"}), 500

    filename = f"session_{session_id}_{'segment_' + str(segment_index) if segment_index is not None else 'full'}.wav"
    return send_file(audio_file, mimetype="audio/wav", as_attachment=True, download_name=filename)


if __name__ == "__main__":
    app.run(debug=True, threaded=True)