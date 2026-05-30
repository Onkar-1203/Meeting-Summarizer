# AI Meeting Recorder & Summarizer 🎙️

An end-to-end NLP web application that captures live meeting audio, transcribes speech in real time, bypasses transformer token limits using a custom chunking pipeline, auto-classifies discussion topics via zero-shot inference, and delivers a formatted Minutes of Meeting — downloadable or straight to your inbox.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                  Frontend (HTML/JS)                  │
│         Chat UI → REST API calls to Flask            │
└────────────────────────┬────────────────────────────┘
                         │ HTTP POST
┌────────────────────────▼────────────────────────────┐
│                Flask Backend (app.py)                │
│         Session management · Request routing         │
└────────────────────────┬────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────┐
│            MeetingRecorder (Core Engine)             │
│                                                      │
│  ┌──────────────┐   ┌──────────────┐                │
│  │   _record_   │──▶│  _finalize_  │                │
│  │    audio()   │   │   segment()  │                │
│  └──────────────┘   └──────────────┘                │
│         │                                            │
│         ▼                                            │
│  ┌──────────────┐   ┌──────────────┐                │
│  │  _generate_  │   │  _identify_  │                │
│  │   summary()  │   │   topics()   │                │
│  └──────────────┘   └──────────────┘                │
└────────────────────────┬────────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        │                                 │
┌───────▼──────┐                ┌─────────▼────────┐
│  NLP Layer   │                │  Output Layer    │
│              │                │                  │
│ distilbart-  │                │ FPDF (PDF)       │
│ cnn-12-6     │                │ Flask-Mail       │
│ bart-large-  │                │ WAV Export       │
│ mnli         │                │                  │
└──────────────┘                └──────────────────┘
```

---

## 🚀 The Problem It Solves

Meetings generate hours of unstructured audio that nobody revisits. Standard transformer models can't handle long transcripts — they hit hard token limits (512–1024 tokens) and fail silently.

This project solves that by implementing a **custom text-chunking algorithm** that splits any transcript into processable segments, runs each through a Hugging Face summarization model, and reassembles them into a clean executive summary — no token limit, no data loss.

---

## ✨ Core Features

- **Real-Time Audio Transcription** — Captures live microphone input via PyAudio with dynamic ambient noise adjustment and phrase-level segmentation.
- **Token-Limit Bypassing** — A chunking algorithm splits transcripts of any length into 900-character segments, summarizes each independently, and merges results.
- **Abstractive Summarization** — `sshleifer/distilbart-cnn-12-6` generates human-like summaries instead of just extracting existing sentences.
- **Zero-Shot Topic Classification** — `facebook/bart-large-mnli` tags discussions across 12 business categories (Software Development, Financial Planning, Product Design, etc.) with no task-specific training.
- **Minutes of Meeting Export** — Compiles session metadata, executive summary, and per-segment breakdowns into a formatted PDF or plain text file.
- **Automated Email Delivery** — Sends MoM PDF directly to all stakeholders via Gmail SMTP using Flask-Mail.
- **GPU Acceleration** — Auto-detects CUDA and falls back to CPU seamlessly.

---

## 🧠 State Management

Each recording session is managed via a `MeetingRecorder` instance stored in a global `recordings` dict:

| Field | Purpose |
| :--- | :--- |
| `session_id` | Unique UUID per meeting session |
| `is_recording` | Controls the background audio capture thread |
| `segments` | List of finalized transcript chunks with timestamps |
| `current_segment` | Buffer accumulating live audio and text |
| `summary` | Final executive summary generated on stop |
| `topics` | Zero-shot classified topic labels |
| `start_time` | Session start timestamp |

Completed sessions move into `session_data` dict for retrieval, export, and email delivery.

---

## 🛠️ Tech Stack

| Category | Technologies |
| :--- | :--- |
| **Backend** | Python, Flask, Flask-Mail |
| **Machine Learning** | PyTorch, Hugging Face Transformers (`pipeline`) |
| **NLP Models** | `sshleifer/distilbart-cnn-12-6`, `facebook/bart-large-mnli` |
| **Audio Processing** | SpeechRecognition, PyAudio, NumPy, SciPy |
| **Output & Delivery** | FPDF (PDF generation), Gmail SMTP |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |

---

## 💻 Local Setup & Installation

### Prerequisites

- Python 3.8+
- A working microphone
- Internet connection (for Google Speech Recognition + model downloads on first run)
- Gmail App Password for email features → [How to get one](https://support.google.com/accounts/answer/185833)

### 1. Clone the Repository

```bash
git clone https://github.com/your-username/ai-meeting-recorder.git
cd ai-meeting-recorder
```

### 2. Create a Virtual Environment

```bash
python -m venv venv

source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows
```

### 3. Install PyAudio System Dependencies

```bash
# Ubuntu / Debian
sudo apt-get install portaudio19-dev python3-dev

# macOS
brew install portaudio

# Windows — works directly via pip
```

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

> On first run, Hugging Face downloads the AI models (~1–2 GB). Keep your internet connection stable.

### 5. Set Environment Variables

```bash
# macOS / Linux
export MAIL_USERNAME="your_email@gmail.com"
export MAIL_APP_PASSWORD="your_app_password"

# Windows
set MAIL_USERNAME=your_email@gmail.com
set MAIL_APP_PASSWORD=your_app_password
```

Or create a `.env` file in the root:

```env
MAIL_USERNAME=your_email@gmail.com
MAIL_APP_PASSWORD=your_app_password
```

> Never commit credentials. Ensure `.env` is in your `.gitignore`.

### 6. Run the App

```bash
python app.py
```

Visit `http://127.0.0.1:5000` in your browser.

---

## 📁 Project Structure

```
ai-meeting-recorder/
│
├── app.py                   # Flask server, MeetingRecorder class, all routes
├── requirements.txt
├── .gitignore
├── README.md
│
└── templates/
    └── index.html           # Chat UI (vanilla HTML/CSS/JS)
```

---

## 📡 API Reference

### Session Management

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/start_meeting` | Start a new session. Returns a `session_id`. |
| `POST` | `/stop_meeting` | Stop recording. Triggers summarization + topic detection. |
| `GET` | `/list_sessions` | List all completed sessions. |
| `GET` | `/get_session_data?session_id=<id>` | Full transcript, summary, and topics for a session. |

### Content & Export

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/summarize_text` | Summarize any text. Body: `{ "text": "..." }` |
| `GET` | `/minutes?session_id=<id>&format=pdf` | Download MoM as PDF or TXT. |
| `POST` | `/minutes` | Email MoM PDF. Body: `{ "session_id": "...", "emails": ["a@b.com"] }` |
| `GET` | `/get_audio?session_id=<id>` | Download full session audio as WAV. |
| `GET` | `/get_audio?session_id=<id>&segment_index=0` | Download a specific segment as WAV. |

---

## 🎯 Agent Capabilities

| Capability | Implementation |
| :--- | :--- |
| Speech Transcription | Google Speech Recognition API with dynamic noise threshold |
| Chunking | 900-char segments to stay under the 1024-token model limit |
| Summarization | `distilbart-cnn-12-6` — abstractive, not extractive |
| Topic Detection | `bart-large-mnli` zero-shot across 12 business categories |
| MoM Generation | Compiled from session metadata + segment summaries |
| Email Delivery | Flask-Mail via Gmail SMTP with PDF attachment |
| Memory | Full segment history persisted in `MeetingRecorder` state per session |

---

## ⚠️ Known Limitations

- Session data is stored **in memory** — lost on server restart. SQLite or PostgreSQL would fix this.
- Audio is captured from the **server machine's microphone**, not the user's browser directly.
- Google Speech Recognition **requires internet**. Whisper is a planned offline alternative.
- Email is configured for Gmail only — other SMTP providers need manual config changes.

---

## 🔮 Future Improvements

- [ ] Browser-based audio capture via the Web Audio API
- [ ] Persistent session storage with a database
- [ ] Speaker diarization — identify who said what
- [ ] OpenAI Whisper integration for offline transcription
- [ ] Action item extraction from transcripts
- [ ] Docker support for one-command deployment

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.