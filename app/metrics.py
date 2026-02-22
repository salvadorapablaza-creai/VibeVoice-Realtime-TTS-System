"""
Metrics and structured logging for VibeVoice TTS service.

Provides helpers for logging events in JSONL format with high-resolution timestamps.
"""

import json
import time
import uuid
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime


class MetricsLogger:
    """Structured logger for backend events."""
    
    def __init__(self, log_dir: str = "/app/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = self.log_dir / "backend.jsonl"
        
    def _get_timestamp(self) -> float:
        """Get high-resolution monotonic timestamp."""
        return time.perf_counter()
    
    def _get_wall_time(self) -> str:
        """Get human-readable wall-clock time."""
        return datetime.utcnow().isoformat() + "Z"
    
    def log_event(
        self,
        event_type: str,
        request_id: str,
        cfg: float,
        steps: int,
        device: str,
        timestamp: Optional[float] = None,
        **extra_fields
    ):
        """Log a structured event to JSONL."""
        if timestamp is None:
            timestamp = self._get_timestamp()
        
        event = {
            "timestamp": timestamp,
            "wall_time": self._get_wall_time(),
            "event_type": event_type,
            "request_id": request_id,
            "cfg": cfg,
            "steps": steps,
            "device": device,
            **extra_fields
        }
        
        # Write to log file
        with open(self.log_file, "a") as f:
            f.write(json.dumps(event) + "\n")
        
        return event
    
    def log_backend_received(
        self,
        request_id: str,
        cfg: float,
        steps: int,
        device: str,
        text: str,
        timestamp: Optional[float] = None
    ):
        """Log when backend receives a request."""
        return self.log_event(
            "backend_received",
            request_id,
            cfg,
            steps,
            device,
            timestamp,
            text_length=len(text),
            text_preview=text[:100] if len(text) > 100 else text
        )
    
    def log_backend_first_chunk(
        self,
        request_id: str,
        cfg: float,
        steps: int,
        device: str,
        timestamp: Optional[float] = None,
        chunk_size: Optional[int] = None
    ):
        """Log when backend sends first audio chunk."""
        extra = {}
        if chunk_size is not None:
            extra["chunk_size_bytes"] = chunk_size
        
        return self.log_event(
            "backend_first_chunk",
            request_id,
            cfg,
            steps,
            device,
            timestamp,
            chunk_number=0,
            **extra
        )
    
    def log_backend_chunk(
        self,
        request_id: str,
        cfg: float,
        steps: int,
        device: str,
        chunk_number: int,
        timestamp: Optional[float] = None,
        chunk_size: Optional[int] = None
    ):
        """Log when backend sends an audio chunk."""
        extra = {}
        if chunk_size is not None:
            extra["chunk_size_bytes"] = chunk_size
        
        return self.log_event(
            "backend_chunk",
            request_id,
            cfg,
            steps,
            device,
            timestamp,
            chunk_number=chunk_number,
            **extra
        )
    
    def log_backend_finished(
        self,
        request_id: str,
        cfg: float,
        steps: int,
        device: str,
        timestamp: Optional[float] = None,
        total_chunks: Optional[int] = None,
        total_samples: Optional[int] = None
    ):
        """Log when backend finishes generation."""
        extra = {}
        if total_chunks is not None:
            extra["total_chunks"] = total_chunks
        if total_samples is not None:
            extra["total_samples"] = total_samples
        
        return self.log_event(
            "backend_finished",
            request_id,
            cfg,
            steps,
            device,
            timestamp,
            **extra
        )
    
    def log_error(
        self,
        request_id: str,
        error_type: str,
        error_message: str,
        cfg: Optional[float] = None,
        steps: Optional[int] = None,
        device: Optional[str] = None,
        timestamp: Optional[float] = None
    ):
        """Log an error event."""
        return self.log_event(
            "backend_error",
            request_id,
            cfg or 0.0,
            steps or 0,
            device or "unknown",
            timestamp,
            error_type=error_type,
            error_message=error_message
        )


def generate_request_id() -> str:
    """Generate a unique request ID."""
    return f"req_{uuid.uuid4().hex[:8]}"


# Global metrics logger instance
_metrics_logger: Optional[MetricsLogger] = None


def get_metrics_logger() -> MetricsLogger:
    """Get or create the global metrics logger."""
    global _metrics_logger
    if _metrics_logger is None:
        _metrics_logger = MetricsLogger()
    return _metrics_logger
