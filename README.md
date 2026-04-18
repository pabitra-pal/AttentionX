# ⚡ AttentionX — AI-Powered Content Repurposing Engine

> **AttentionX** transforms long-form mentorship/lecture videos into viral short clips automatically — using Whisper ASR, Librosa audio analysis, Claude AI, MediaPipe face detection, and FFmpeg.

---

## 🎬 Demo Video

> **[📹 Watch the live demo →](https://drive.google.com/your-demo-link-here)**  
> *(Replace this link with your Google Drive screen recording)*

---

## 🚀 What It Does

| Feature | How |
|---|---|
| 🎙️ **Transcription** | OpenAI Whisper (word-level timestamps) |
| 📊 **Emotional Peak Detection** | Librosa RMS energy analysis — finds where speakers are most energetic |
| 🤖 **Moment Selection** | Claude AI (Anthropic) picks the top 3–5 viral-worthy moments |
| 😊 **Smart Crop to 9:16** | MediaPipe face detection — speaker stays centred on mobile |
| 💬 **Karaoke Captions** | Word-level SRT captions burnt in via FFmpeg `subtitles` filter |
| 🚀 **Viral Hook Headlines** | Claude AI generates scroll-stopping 8-word headlines per clip |

---

## 🛠️ Tech Stack

- **Backend**: FastAPI + Uvicorn (Python 3.10+)
- **AI / NLP**: Anthropic Claude (`claude-opus-4-5`) + OpenAI Whisper (`base`)
- **Audio Analysis**: Librosa (RMS energy, frame-level smoothing)
- **Computer Vision**: MediaPipe Face Detection + OpenCV
- **Video Processing**: FFmpeg (crop filter + drawtext + subtitles filter)
- **Frontend**: Vanilla HTML/CSS/JS — single file, zero framework

---

## 📦 Setup & Run

### Prerequisites
```bash
# System dependencies
sudo apt install ffmpeg python3-pip

# Python 3.10+
python --version
```

### Installation
```bash
git clone https://github.com/YOUR_USERNAME/attentionx
cd attentionx

pip install -r requirements.txt
```

### Environment Variable
```bash
export ANTHROPIC_API_KEY="sk-ant-your-key-here"
```

### Run
```bash
python main.py
# → Open http://localhost:8000
```

---

## 🏗️ Architecture

```
User uploads video
        │
        ▼
┌──────────────────────────────────────────────────────┐
│                  FastAPI Backend                       │
│                                                      │
│  1. Whisper ASR ──────────► Transcript + timestamps  │
│                                                      │
│  2. Librosa RMS ──────────► Energy peak segments     │
│                                                      │
│  3. Claude AI ────────────► Top 3-5 moments + hooks  │
│         (transcript + peaks → viral selection)       │
│                                                      │
│  4. MediaPipe ────────────► Face position per clip   │
│                                                      │
│  5. FFmpeg ───────────────► Crop + captions + export │
│       • 9:16 crop (face-centred)                    │
│       • Hook headline (first 3 s)                   │
│       • Word-level SRT captions                     │
└──────────────────────────────────────────────────────┘
        │
        ▼
  Downloadable .mp4 clips (TikTok / Reels ready)
```

---

## 🎯 Evaluation Criteria Coverage

| Criterion | Implementation |
|---|---|
| **Impact (20%)** | End-to-end automation: one upload → multiple ready-to-post clips |
| **Innovation (20%)** | Combines LLM sentiment analysis with audio energy for dual-signal peak detection |
| **Technical Execution (20%)** | Clean FastAPI + modular processor; async background jobs; real-time polling |
| **User Experience (25%)** | Dark-themed UI, drag-and-drop, live progress steps, instant download |
| **Presentation (15%)** | Demo video linked above |

---

## 📁 Project Structure

```
attentionx/
├── main.py          # FastAPI app — routes, upload, job management
├── processor.py     # Core pipeline: ASR → peaks → AI → face → FFmpeg
├── requirements.txt
├── README.md
└── static/
    └── index.html   # Single-page frontend (no framework)
```

---

## 🔑 API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Frontend UI |
| `POST` | `/upload` | Upload video → returns `job_id` |
| `GET` | `/status/{job_id}` | Poll processing status + progress |
| `GET` | `/download/{job_id}/{filename}` | Download generated clip |
| `DELETE` | `/job/{job_id}` | Clean up job files |

---

## 💡 Key Design Decisions

1. **Dual-signal peak detection**: Librosa energy peaks AND Claude AI transcript analysis are combined — energy finds *when* the speaker is excited; Claude AI finds *what* is insightful. Better recall than either alone.

2. **Word-level karaoke captions**: Whisper's word timestamps feed directly into SRT format → FFmpeg burns them in. No external captioning service needed.

3. **MediaPipe over dlib**: Lighter, faster face detection for hackathon speed with good accuracy on talking-head videos.

4. **FFmpeg-native rendering**: Rather than MoviePy + ImageMagick (fragile), all final video ops use a single FFmpeg command with a chained `vf` filter — crop → hook text → subtitle captions. Reliable, fast, no extra deps.

---

## 🤝 Built For

**AttentionX AI Hackathon** by [UnsaidTalks Education](https://www.unsaidtalks.com)  
Submission Deadline: 18th April 2026

---

*Made with ⚡ and Claude AI*
