import time
import os
import json
import torch
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from vibevoice_adapter import VibeVoiceAdapter
from metrics import get_metrics_logger, generate_request_id

app = FastAPI(title="VibeVoice Realtime TTS")

# Initialize TTS adapter (singleton)
print("Initializing VibeVoice adapter...")
tts = VibeVoiceAdapter()
print("VibeVoice adapter ready")

# Initialize metrics logger
metrics_logger = get_metrics_logger()


class TTSRequest(BaseModel):
    text: str
    cfg: float | None = None
    steps: int | None = None


@app.get("/health")
def health():
    """Health check endpoint with configuration info."""
    cuda_available = torch.cuda.is_available()
    gpu_name = None
    gpu_vram_gb = None
    gpu_mem_free_gb = None
    gpu_mem_used_gb = None
    gpu_mem_allocated_mb = None
    gpu_mem_reserved_mb = None
    proc_rss_mb = None
    if cuda_available:
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            gpu_vram_gb = round(props.total_memory / (1024 ** 3), 2)
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            gpu_mem_free_gb = round(free_bytes / (1024 ** 3), 2)
            gpu_mem_used_gb = round((total_bytes - free_bytes) / (1024 ** 3), 2)
            gpu_mem_allocated_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
            gpu_mem_reserved_mb = round(torch.cuda.memory_reserved() / (1024 ** 2), 1)
        except Exception:
            gpu_name = "unknown"
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as handle:
            parts = handle.read().strip().split()
            if len(parts) >= 2:
                rss_pages = int(parts[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                proc_rss_mb = round((rss_pages * page_size) / (1024 ** 2), 1)
    except Exception:
        proc_rss_mb = None
    return {
        "status": "healthy",
        "device": tts.device,
        "cfg_default": tts.cfg_default,
        "steps_default": tts.steps_default,
        "sample_rate": tts.sample_rate,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_vram_gb": gpu_vram_gb,
        "gpu_mem_free_gb": gpu_mem_free_gb,
        "gpu_mem_used_gb": gpu_mem_used_gb,
        "gpu_mem_allocated_mb": gpu_mem_allocated_mb,
        "gpu_mem_reserved_mb": gpu_mem_reserved_mb,
        "proc_rss_mb": proc_rss_mb,
    }


@app.post("/tts")
def tts_blocking(req: TTSRequest):
    """Legacy blocking TTS endpoint (for compatibility)."""
    t0 = time.time()
    cfg = req.cfg or tts.cfg_default
    steps = req.steps or tts.steps_default
    
    return {
        "status": "ok",
        "cfg": cfg,
        "steps": steps,
        "note": "Use WebSocket endpoint /ws/tts for streaming",
        "response_time_s": round(time.time() - t0, 3),
    }


@app.websocket("/ws/tts")
async def websocket_tts_endpoint(websocket: WebSocket):
    """WebSocket endpoint for streaming TTS.
    
    Protocol:
    1. Client sends JSON config: {"text": "...", "cfg": 3.0, "steps": 5}
    2. Server sends JSON events (text frames) and audio chunks (binary frames)
    3. Audio format: PCM16, 24kHz, mono, little-endian
    """
    await websocket.accept()
    request_id = generate_request_id()
    
    try:
        # Receive initial configuration from client
        config_data = await websocket.receive_text()
        config = json.loads(config_data)
        
        # Extract parameters
        text = config.get("text", "")
        cfg = config.get("cfg", tts.cfg_default)
        steps = config.get("steps", tts.steps_default)
        speaker = config.get("speaker", None)
        
        if not text:
            await websocket.send_text(json.dumps({
                "event": "error",
                "message": "Text field is required",
                "request_id": request_id
            }))
            await websocket.close()
            return
        
        # Log request received
        t0 = time.perf_counter()
        metrics_logger.log_backend_received(
            request_id=request_id,
            cfg=cfg,
            steps=steps,
            device=tts.device,
            text=text,
            timestamp=t0
        )
        
        # Send acknowledgment
        await websocket.send_text(json.dumps({
            "event": "backend_received",
            "request_id": request_id,
            "cfg": cfg,
            "steps": steps,
            "device": tts.device,
            "sample_rate": tts.sample_rate,
            "timestamp": t0
        }))
        
        # Generate and stream audio
        chunk_count = 0
        first_chunk_sent = False
        total_samples = 0
        
        async for audio_chunk in tts.generate_stream(text, cfg, steps, speaker):
            chunk_timestamp = time.perf_counter()
            
            # Log first chunk
            if not first_chunk_sent:
                metrics_logger.log_backend_first_chunk(
                    request_id=request_id,
                    cfg=cfg,
                    steps=steps,
                    device=tts.device,
                    timestamp=chunk_timestamp,
                    chunk_size=len(audio_chunk)
                )
                
                # Send first chunk event
                await websocket.send_text(json.dumps({
                    "event": "backend_first_chunk",
                    "request_id": request_id,
                    "timestamp": chunk_timestamp,
                    "ttfb": chunk_timestamp - t0
                }))
                
                first_chunk_sent = True
            
            # Send audio chunk as binary frame
            await websocket.send_bytes(audio_chunk)
            
            # Log chunk
            metrics_logger.log_backend_chunk(
                request_id=request_id,
                cfg=cfg,
                steps=steps,
                device=tts.device,
                chunk_number=chunk_count,
                timestamp=chunk_timestamp,
                chunk_size=len(audio_chunk)
            )
            
            chunk_count += 1
            total_samples += len(audio_chunk) // 2  # 2 bytes per sample (PCM16)
        
        # Log finished
        t_finish = time.perf_counter()
        metrics_logger.log_backend_finished(
            request_id=request_id,
            cfg=cfg,
            steps=steps,
            device=tts.device,
            timestamp=t_finish,
            total_chunks=chunk_count,
            total_samples=total_samples
        )
        
        # Send finished event
        await websocket.send_text(json.dumps({
            "event": "backend_finished",
            "request_id": request_id,
            "timestamp": t_finish,
            "total_time": t_finish - t0,
            "total_chunks": chunk_count,
            "total_samples": total_samples,
            "duration_seconds": total_samples / tts.sample_rate
        }))
        
    except WebSocketDisconnect:
        print(f"Client disconnected: {request_id}")
        metrics_logger.log_error(
            request_id=request_id,
            error_type="websocket_disconnect",
            error_message="Client disconnected during generation",
            cfg=cfg if 'cfg' in locals() else None,
            steps=steps if 'steps' in locals() else None,
            device=tts.device
        )
    except Exception as e:
        print(f"Error in WebSocket endpoint: {e}")
        import traceback
        traceback.print_exc()
        
        metrics_logger.log_error(
            request_id=request_id,
            error_type=type(e).__name__,
            error_message=str(e),
            cfg=cfg if 'cfg' in locals() else None,
            steps=steps if 'steps' in locals() else None,
            device=tts.device
        )
        
        try:
            await websocket.send_text(json.dumps({
                "event": "error",
                "request_id": request_id,
                "message": str(e),
                "error_type": type(e).__name__,
                "cfg": cfg if 'cfg' in locals() else None,
                "steps": steps if 'steps' in locals() else None,
                "device": tts.device
            }))
        except:
            pass
    finally:
        try:
            await websocket.close()
        except:
            pass


# Serve static web UI
web_dir = Path(__file__).parent.parent / "web"
if web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")
    
    @app.get("/")
    async def serve_index():
        """Serve the main UI page."""
        index_file = web_dir / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return {"message": "UI not found. Check web/ directory."}
