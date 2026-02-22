# VibeVoice Realtime TTS System

Local GPU-backed streaming text-to-speech service with WebSocket audio streaming, structured metrics, and engineering analysis tools.

## Features

- ✅ **WebSocket Streaming**: Real-time audio streaming with low latency
- ✅ **GPU Acceleration**: CUDA support with automatic CPU fallback
- ✅ **Structured Metrics**: JSONL logging with high-resolution timestamps
- ✅ **Web UI**: Minimal interface for testing and parameter tuning
- ✅ **Log Analysis**: Tools to generate performance tables and insights
- ✅ **Configurable**: Adjust CFG and diffusion steps per request

## Architecture

```
vibevoice-local-demo/
├─ docker/
│  ├─ Dockerfile.gpu         # GPU-enabled container
│  ├─ docker-compose.yml     # Orchestration config
│  └─ logs/                  # Persistent log directory
├─ app/
│  ├─ server.py              # FastAPI WebSocket server
│  ├─ vibevoice_adapter.py   # Core TTS adapter
│  ├─ metrics.py             # Structured logging
│  └─ requirements.txt       # Python dependencies
├─ web/
│  ├─ index.html             # Minimal web UI
│  └─ app.js                 # WebSocket client + audio playback
├─ scripts/
│  ├─ summarize_logs.py      # Log analysis tool
│  └─ requirements.txt       # Script dependencies
└─ README.md
```

## Prerequisites

- Docker with GPU support (NVIDIA Docker runtime)
- NVIDIA GPU with CUDA 12.4+ support
- Docker Compose 3.9+

## Environment Variables

The following environment variables can be configured:

- `MODEL_ID` - HuggingFace model ID (default: `microsoft/VibeVoice-Realtime-0.5B`)
- `DEVICE` - Device to use for inference (default: `cuda`)
- `CFG_DEFAULT` - Default classifier-free guidance scale (default: `3.0`)
- `STEPS_DEFAULT` - Default number of inference steps (default: `5`)

These are set in the Dockerfile and can be overridden in `docker-compose.yml`.

## Quick Start

### 1. Start the Service

```bash
cd vibevoice-local-demo/docker
docker-compose up --build
```

The service will start on `http://localhost:8000`.

Initial model loading takes ~1-2 minutes. Watch for:
```
VibeVoice adapter initialized successfully
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 2. Access the Web UI

Open your browser to:
```
http://localhost:8000
```

You'll see a minimal interface with:
- Text input field
- CFG slider (1.0 - 5.0)
- Steps slider (1 - 10)
- Real-time metrics display
- Event log console

### 3. Generate Speech

1. Enter text in the input field
2. Adjust CFG (guidance scale) and Steps as desired
3. Click "Generate Speech"
4. Audio will stream and play automatically
5. Observe TTFB and other metrics in real-time

## API Endpoints

### GET /health

Health check endpoint with configuration info.

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "device": "cuda",
  "cfg_default": 3.0,
  "steps_default": 5,
  "sample_rate": 24000
}
```

### WebSocket /ws/tts

Streaming TTS endpoint (primary interface).

**Protocol:**

1. Client connects to `ws://localhost:8000/ws/tts`
2. Client sends JSON config as first message:
   ```json
   {
     "text": "Hello world",
     "cfg": 3.0,
     "steps": 5,
     "speaker": null
   }
   ```
3. Server streams:
   - JSON control events (text frames)
   - PCM16 audio chunks (binary frames, 24kHz mono)

**Control Events:**
- `backend_received`: Request acknowledged
- `backend_first_chunk`: First audio chunk sent (includes TTFB)
- `backend_finished`: Generation complete (includes total time)
- `error`: Error occurred

**Audio Format:**
- Format: PCM16
- Sample Rate: 24 kHz
- Channels: Mono
- Byte Order: Little-endian
- Chunk Size: ~2400 samples (~100ms)

### POST /tts (Legacy)

Blocking endpoint for compatibility. Returns immediately with config info.
Use WebSocket endpoint for actual streaming.

## Performance Analysis

### Viewing Logs

Logs are written to `docker/logs/backend.jsonl` in JSONL format:

```bash
tail -f docker/logs/backend.jsonl
```

Each line is a structured JSON event with:
- `timestamp`: High-resolution monotonic time
- `event_type`: Event category
- `request_id`: Unique request identifier
- `cfg`, `steps`, `device`: Configuration
- Additional event-specific fields

### Analyzing Performance

Use the log summarizer to generate tables:

```bash
cd scripts
python summarize_logs.py --format markdown --stats
```

**Markdown output:**
```
| Request | CFG | Steps | Backend TTFB (ms) | Total Time (s) | Chunks | Avg Interval (ms) | Audio (s) | Device |
|---------|-----|-------|-------------------|----------------|--------|-------------------|-----------|--------|
| req_abc  | 3.0 | 5     | 234              | 2.45           | 24     | 102              | 2.40      | cuda   |
```

**CSV output:**
```bash
python summarize_logs.py --format csv -o performance.csv
```

**Summary statistics:**
```bash
python summarize_logs.py --stats
```

Output:
```
=== Summary Statistics ===
Total requests: 10
Successful: 10
Errors: 0

Averages (successful requests):
  Backend TTFB: 245 ms
  Total Time: 2.34 s
  Chunks: 23
```

## Configuration Tuning

### CFG Scale (Classifier-Free Guidance)

- **Lower (1.0-2.0)**: Faster, more creative, less controlled
- **Medium (2.5-3.5)**: Balanced quality and speed
- **Higher (4.0-5.0)**: More controlled, slower, may sound robotic

**Recommended**: Start with 3.0, reduce to 2.0 for lower latency.

### Diffusion Steps

- **Fewer (1-3)**: Very fast, acceptable quality for real-time
- **Medium (4-6)**: Good balance (default: 5)
- **More (7-10)**: Diminishing returns, slower

**Recommended**: 3-5 steps for real-time applications.

## Development

### Project Structure

- **`app/server.py`**: FastAPI WebSocket server with endpoint logic
- **`app/vibevoice_adapter.py`**: Core TTS model adapter (isolated from server)
- **`app/metrics.py`**: Structured logging helpers
- **`web/`**: Static UI files
- **`scripts/`**: Analysis tools

### Hot Reload

Volume mounts enable live code updates:
- Edit `app/*.py` → restart container
- Edit `web/*` → refresh browser

```bash
docker-compose restart
```

### Manual Docker Build

```bash
cd docker
docker build -f Dockerfile.gpu -t vibevoice-local:gpu ..
docker run --gpus all -p 8000:8000 -v $(pwd)/logs:/app/logs vibevoice-local:gpu
```

## Troubleshooting

### GPU Not Detected

Check NVIDIA Docker runtime:
```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

If this fails, install NVIDIA Container Toolkit.

### Model Loading Slow

First run downloads ~1GB model from HuggingFace. Subsequent runs are faster.

### Audio Not Playing

Ensure browser supports Web Audio API (Chrome, Firefox, Edge).
Check browser console for errors.

### Logs Not Persisting

Ensure `docker/logs/` directory exists with write permissions:
```bash
mkdir -p docker/logs
chmod 777 docker/logs
```

## Technical Details

### Audio Pipeline

1. Text → VibeVoice model → Float32 audio
2. Convert to PCM16 (int16, little-endian)
3. Stream as binary WebSocket frames (~100ms chunks)
4. Client decodes PCM16 → Float32
5. Web Audio API playback

### Timing Measurement

- **Frontend TTFB**: Time from button click to first audio chunk arrival
- **Backend TTFB**: Time from request receipt to first chunk sent
- **Total Time**: Complete generation duration
- **Chunk Interval**: Average time between chunks

### Error Handling

- Model errors logged to `backend.jsonl`
- WebSocket disconnects handled gracefully
- Automatic fallback to CPU if CUDA unavailable
- FlashAttention2 fallback to SDPA if unavailable

## System Requirements

- **OS**: Linux, macOS, Windows (with WSL2)
- **GPU**: NVIDIA with CUDA 12.4+ support (8GB+ VRAM recommended)
- **RAM**: 16GB+ recommended
- **Docker**: 20.10+ with GPU support
- **Browser**: Chrome 90+, Firefox 88+, Edge 90+

## License

This demo uses the VibeVoice model from Microsoft.
See [microsoft/VibeVoice](https://github.com/microsoft/VibeVoice) for model license.
