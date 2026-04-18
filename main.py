"""
AttentionX - AI-Powered Content Repurposing Engine
Turns long-form videos into viral short clips automatically.
"""

from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import uuid, os, shutil

# ── Setup directories ─────────────────────────────────────────────
for d in ["static", "uploads", "outputs"]:
    Path(d).mkdir(exist_ok=True)

app = FastAPI(title="AttentionX", description="AI-Powered Content Repurposing Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory="static"), name="static")

# ── In-memory job store (use Redis/DB in production) ──────────────
jobs: dict = {}


# ── Routes ────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return FileResponse("static/index.html")


@app.post("/upload")
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """Accept a video upload and kick off async processing."""
    allowed = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type '{ext}'. Allowed: {allowed}")

    job_id = str(uuid.uuid4())
    upload_path = f"uploads/{job_id}{ext}"

    content = await file.read()
    with open(upload_path, "wb") as f:
        f.write(content)

    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "message": "Video uploaded — analysis starting...",
        "filename": file.filename,
        "clips": [],
        "transcript_preview": "",
        "error": None,
    }

    background_tasks.add_task(_run_processing, job_id, upload_path)
    return {"job_id": job_id}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/download/{job_id}/{filename}")
async def download_clip(job_id: str, filename: str):
    path = f"outputs/{job_id}/{filename}"
    if not os.path.exists(path):
        raise HTTPException(404, "Clip not found")
    return FileResponse(path, media_type="video/mp4", filename=filename)


@app.delete("/job/{job_id}")
async def delete_job(job_id: str):
    if job_id in jobs:
        del jobs[job_id]
    folder = f"outputs/{job_id}"
    if os.path.exists(folder):
        shutil.rmtree(folder)
    return {"deleted": job_id}


# ── Background worker ─────────────────────────────────────────────

def _run_processing(job_id: str, video_path: str):
    """Runs in a thread pool via FastAPI BackgroundTasks."""
    try:
        from processor import VideoProcessor
        VideoProcessor(job_id, video_path, jobs).process()
    except Exception as exc:
        jobs[job_id].update({"status": "error", "error": str(exc), "progress": 0})
        raise


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
