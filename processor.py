# -*- coding: utf-8 -*-
"""
processor.py - Core AI + Video Processing Pipeline
"""
 
import os
import json
import subprocess
import re
from pathlib import Path
 
import numpy as np
import librosa
import whisper
import mediapipe as mp
import cv2
import google.generativeai as genai
 
 
def _update(jobs: dict, job_id: str, **kwargs):
    jobs[job_id].update(kwargs)
 
 
class VideoProcessor:
    def __init__(self, job_id: str, video_path: str, jobs: dict):
        self.job_id = job_id
        self.video_path = video_path
        self.jobs = jobs
        self.output_dir = Path(f"outputs/{job_id}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
 
    def _upd(self, status: str, progress: int, message: str):
        _update(self.jobs, self.job_id,
                status=status, progress=progress, message=message)
 
    def _fmt(self, seconds: float) -> str:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"
 
    def _parse_time(self, t: str) -> float:
        parts = t.strip().split(":")
        return int(parts[0]) * 60 + int(parts[1])
 
    def transcribe(self) -> dict:
        self._upd("transcribing", 10, "Transcribing audio with Whisper...")
        model = whisper.load_model("base")
        result = model.transcribe(self.video_path, word_timestamps=True, verbose=False)
        preview = " ".join(seg["text"].strip() for seg in result.get("segments", [])[:5])
        _update(self.jobs, self.job_id, transcript_preview=preview[:300])
        return result
 
    def detect_audio_peaks(self, duration: float) -> list:
        self._upd("analyzing", 25, "Detecting emotional energy peaks...")
        y, sr = librosa.load(self.video_path, sr=None, mono=True)
        hop_length = sr // 10
        frame_length = sr // 2
        rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
        times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)
        from scipy.ndimage import uniform_filter1d
        rms_smooth = uniform_filter1d(rms.astype(float), size=20)
        threshold = float(np.percentile(rms_smooth, 72))
        segments, in_seg, seg_start = [], False, 0.0
        for t, r in zip(times, rms_smooth):
            if r >= threshold and not in_seg:
                seg_start, in_seg = t, True
            elif r < threshold and in_seg:
                if t - seg_start >= 20.0:
                    segments.append({
                        "start":  round(float(seg_start), 2),
                        "end":    round(float(t), 2),
                        "energy": round(float(np.mean(rms_smooth[(times >= seg_start) & (times <= t)])), 6),
                    })
                in_seg = False
        merged = []
        for seg in segments:
            if merged and seg["start"] - merged[-1]["end"] < 4.0:
                merged[-1]["end"] = seg["end"]
            else:
                merged.append(dict(seg))
        for s in merged:
            s["end"] = min(s["end"], duration)
        merged.sort(key=lambda x: -x["energy"])
        return merged[:8]
 
    def ai_select_moments(self, transcript: dict, peaks: list, duration: float) -> list:
        self._upd("ai_analysis", 45, "AI selecting viral moments...")
        seg_lines = []
        for seg in transcript.get("segments", []):
            seg_lines.append(f"[{self._fmt(seg['start'])} - {self._fmt(seg['end'])}] {seg['text'].strip()}")
        transcript_text = "\n".join(seg_lines)[:4000]
 
        prompt = f"""
You are an expert viral-content strategist for TikTok and Instagram Reels.
Analyze the following video transcript and identify the 3 to 5 BEST clips for short-form content.
Each clip MUST:
- Be between 30 and 90 seconds
- Contain high emotional impact, insight, or viral potential
- Be clear and self-contained (makes sense alone)
 
Transcript:
{transcript_text}
 
Return ONLY in the following format (no extra text):
[start_time - end_time] | Hook title
 
Example:
[00:45 - 01:20] | This mistake is ruining your career
[05:10 - 05:50] | The mindset shift that changes everything
"""
 
        genai.configure(api_key=os.environ["GEMINI_API_KEY"])
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        raw = response.text.strip()
 
        validated = []
        for line in raw.splitlines():
            match = re.match(r'\[(\d+:\d+)\s*-\s*(\d+:\d+)\]\s*\|\s*(.+)', line.strip())
            if match:
                s = self._parse_time(match.group(1))
                e = self._parse_time(match.group(2))
                hook = match.group(3).strip()
                if e - s < 10 or s < 0:
                    continue
                validated.append({
                    "start":         round(s, 2),
                    "end":           round(min(e, duration), 2),
                    "hook":          hook[:80],
                    "reason":        "Selected by AI as high-impact moment",
                    "caption_style": "bold_white",
                })
        return validated[:5]
 
    def detect_face_crop(self, start: float):
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        detector = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.45)
        cx_vals = []
        for offset in np.linspace(0, 4, 8):
            frame_no = int((start + offset) * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
            ret, frame = cap.read()
            if not ret:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = detector.process(rgb)
            if res.detections:
                bb = res.detections[0].location_data.relative_bounding_box
                cx_vals.append((bb.xmin + bb.width / 2) * W)
        cap.release()
        detector.close()
        if not cx_vals:
            return None
        cx = float(np.median(cx_vals))
        target_w = int(H * 9 / 16)
        x1 = max(0, min(int(cx - target_w / 2), W - target_w))
        return {"x": x1, "y": 0, "w": target_w, "h": H}
 
    def build_word_srt(self, transcript: dict, clip_start: float, clip_end: float) -> str:
        words = []
        for seg in transcript.get("segments", []):
            for w in seg.get("words", []):
                ws = float(w.get("start", 0))
                we = float(w.get("end", ws + 0.3))
                if ws >= clip_start and we <= clip_end:
                    words.append({"word": w["word"].strip(), "start": ws - clip_start, "end": we - clip_start})
        entries, chunk, idx = [], [], 1
        for w in words:
            chunk.append(w)
            if len(chunk) >= 4:
                entries.append((idx, chunk[0]["start"], chunk[-1]["end"], " ".join(c["word"] for c in chunk)))
                idx += 1
                chunk = []
        if chunk:
            entries.append((idx, chunk[0]["start"], chunk[-1]["end"], " ".join(c["word"] for c in chunk)))
        def fmt(t):
            return f"{int(t//3600):02d}:{int((t%3600)//60):02d}:{int(t%60):02d},{int((t%1)*1000):03d}"
        lines = []
        for idx, t0, t1, text in entries:
            lines += [str(idx), f"{fmt(t0)} --> {fmt(t1)}", text.upper(), ""]
        return "\n".join(lines)
 
    def render_clip(self, i: int, info: dict, transcript: dict, crop) -> dict:
        self._upd("rendering", 65 + i * 8, f"Rendering clip {i+1}: {info['hook'][:30]}...")
        start    = info["start"]
        end      = info["end"]
        duration = end - start
        hook_text = info["hook"].upper()
        style    = info.get("caption_style", "bold_white")
        out_path = str(self.output_dir / f"clip_{i+1:02d}.mp4")
        srt_path = str(self.output_dir / f"clip_{i+1:02d}.srt")
        srt = self.build_word_srt(transcript, start, end)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(srt)
        styles = {
            "bold_white":     ("white",  "black", "0x00000088"),
            "yellow_outline": ("yellow", "black", "0x00000099"),
            "fire_red":       ("red",    "white", "0x00000099"),
        }
        fc, oc, bgc = styles.get(style, styles["bold_white"])
        crop_filter = f"crop={crop['w']}:{crop['h']}:{crop['x']}:{crop['y']}" if crop else "crop=ih*9/16:ih:(iw-ih*9/16)/2:0"
        hook_safe = hook_text.replace("'", r"\'").replace(":", r"\:")
        hook_filter = (
            f"drawtext=text='{hook_safe}':fontsize=44:fontcolor={fc}"
            f":bordercolor={oc}:borderw=3:box=1:boxcolor={bgc}:boxborderw=8"
            f":x=(w-text_w)/2:y=h*0.06:enable='between(t,0,3)'"
        )
        srt_escaped = srt_path.replace("\\", "/").replace(":", r"\:")
        subtitle_filter = (
            f"subtitles='{srt_escaped}':force_style='Fontsize=28,PrimaryColour=&H00FFFFFF,"
            f"OutlineColour=&H00000000,Outline=2,Bold=1,Alignment=2,MarginV=60'"
        )
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(start), "-t", str(duration),
            "-i", self.video_path,
            "-vf", f"{crop_filter},{hook_filter},{subtitle_filter}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"FFmpeg error (clip {i+1}):\n{result.stderr[-800:]}")
            return None
        size_mb = round(os.path.getsize(out_path) / 1_048_576, 2)
        return {
            "filename": f"clip_{i+1:02d}.mp4",
            "hook":     info["hook"],
            "reason":   info["reason"],
            "start":    start,
            "end":      end,
            "duration": round(duration, 1),
            "size_mb":  size_mb,
            "style":    style,
        }
 
    def process(self):
        try:
            probe = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", self.video_path],
                capture_output=True, text=True
            )
            duration = 60.0
            try:
                info = json.loads(probe.stdout)
                for stream in info.get("streams", []):
                    if stream.get("codec_type") == "video":
                        duration = float(stream.get("duration", 60))
                        break
            except Exception:
                pass
 
            transcript = self.transcribe()
            peaks      = self.detect_audio_peaks(duration)
            moments    = self.ai_select_moments(transcript, peaks, duration)
 
            if not moments:
                raise ValueError("No viable moments found. Try a longer video.")
 
            clips = []
            for i, moment in enumerate(moments):
                crop = self.detect_face_crop(moment["start"])
                clip = self.render_clip(i, moment, transcript, crop)
                if clip:
                    clips.append(clip)
                _update(self.jobs, self.job_id, clips=clips)
 
            _update(self.jobs, self.job_id,
                    status="complete", progress=100,
                    message=f"Done! Generated {len(clips)} viral clip{'s' if len(clips) != 1 else ''}.",
                    clips=clips)
 
        except Exception as exc:
            _update(self.jobs, self.job_id,
                    status="error", progress=0,
                    message=f"Error: {exc}", error=str(exc))
            raise