import os
import copy
from pathlib import Path
import torch
import numpy as np
from typing import AsyncGenerator, Optional, Dict, Any, Tuple
import asyncio
from concurrent.futures import ThreadPoolExecutor

from vibevoice.modular.modeling_vibevoice_streaming_inference import (
    VibeVoiceStreamingForConditionalGenerationInference,
)
from vibevoice.processor.vibevoice_streaming_processor import (
    VibeVoiceStreamingProcessor,
)


class VibeVoiceAdapter:
    """Adapter for VibeVoice Realtime TTS model.
    
    Handles model loading, configuration, and streaming audio generation.
    """
    
    def __init__(self):
        self.model_id = os.getenv("MODEL_ID", "microsoft/VibeVoice-Realtime-0.5B")
        self.device = os.getenv("DEVICE", "cuda")
        self.cfg_default = float(os.getenv("CFG_DEFAULT", 3.0))
        self.steps_default = int(os.getenv("STEPS_DEFAULT", 5))
        self.max_audio_seconds = float(os.getenv("MAX_AUDIO_SECONDS", 30.0))
        self.sample_rate = 24000  # VibeVoice outputs at 24kHz
        self.voice_presets: Dict[str, Path] = {}
        self._voice_cache: Dict[str, Any] = {}
        self.default_voice_key: Optional[str] = None
        
        # Thread pool for blocking model operations
        self.executor = ThreadPoolExecutor(max_workers=1)

        if self.device == "cuda" and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            self.device = "cpu"

        print(f"Loading VibeVoice model: {self.model_id}")
        self.processor = VibeVoiceStreamingProcessor.from_pretrained(self.model_id)
        
        # Verify processor has tokenizer
        if not hasattr(self.processor, 'tokenizer') or self.processor.tokenizer is None:
            raise RuntimeError("Processor tokenizer is missing or None")
        print(f"Processor tokenizer loaded: {type(self.processor.tokenizer).__name__}")

        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        attn = "flash_attention_2" if self.device == "cuda" else "sdpa"

        try:
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                device_map="cuda" if self.device == "cuda" else None,
                attn_implementation=attn,
            )
            print(f"Model loaded with {attn} attention")
        except Exception as e:
            print(f"FlashAttention2 failed, falling back to SDPA: {e}")
            self.model = VibeVoiceStreamingForConditionalGenerationInference.from_pretrained(
                self.model_id,
                torch_dtype=dtype,
                device_map=None,
                attn_implementation="sdpa",
            )

        # CRITICAL: Set tokenizer on model - the model's generate() method expects self.tokenizer
        # The model code does: tokenizer.convert_tokens_to_ids("<|image_pad|>")
        # where tokenizer comes from self.tokenizer or a related attribute.
        self._apply_tokenizer_to_model(self.processor.tokenizer, context="init")
        if not self._has_model_tokenizer():
            raise RuntimeError("Model tokenizer is None after initialization")

        self.model.eval()
        self._configure_noise_scheduler()
        self.model.set_ddpm_inference_steps(self.steps_default)
        self.voice_presets = self._load_voice_presets()
        preset_name = os.getenv("VOICE_PRESET")
        self.default_voice_key = self._determine_voice_key(preset_name)
        self._ensure_voice_cached(self.default_voice_key)
        print("VibeVoice adapter initialized successfully")
    
    def _configure_noise_scheduler(self) -> None:
        """Align noise scheduler settings with the official demo defaults."""
        try:
            self.model.model.noise_scheduler = self.model.model.noise_scheduler.from_config(
                self.model.model.noise_scheduler.config,
                algorithm_type="sde-dpmsolver++",
                beta_schedule="squaredcos_cap_v2",
            )
            print("Noise scheduler configured for streaming inference")
        except Exception as exc:
            print(f"Warning: failed to configure noise scheduler: {exc}")

    def _load_voice_presets(self) -> Dict[str, Path]:
        env_dir = os.getenv("VOICE_PRESET_DIR")
        if env_dir:
            voices_dir = Path(env_dir)
        else:
            # Default to demo voices directory in the repo
            voices_dir = Path("/opt/VibeVoice/demo/voices/streaming_model")
        if not voices_dir.exists():
            raise RuntimeError(f"Voices directory not found: {voices_dir}")

        presets: Dict[str, Path] = {}
        for pt_path in voices_dir.rglob("*.pt"):
            presets[pt_path.stem] = pt_path

        if not presets:
            raise RuntimeError(f"No voice preset (.pt) files found in {voices_dir}")

        print(f"[startup] Found {len(presets)} voice presets")
        return dict(sorted(presets.items()))

    def _determine_voice_key(self, name: Optional[str]) -> str:
        if name and name in self.voice_presets:
            return name

        default_key = "en-WHTest_man"
        if default_key in self.voice_presets:
            return default_key

        first_key = next(iter(self.voice_presets))
        print(f"[startup] Using fallback voice preset: {first_key}")
        return first_key

    def _ensure_voice_cached(self, key: str) -> Any:
        if key not in self.voice_presets:
            raise RuntimeError(f"Voice preset {key!r} not found")

        if key not in self._voice_cache:
            preset_path = self.voice_presets[key]
            print(f"[startup] Loading voice preset {key} from {preset_path}")
            print(f"[startup] Loading prefilled prompt from {preset_path}")
            prefilled_outputs = torch.load(
                preset_path,
                map_location=self.model.device,
                weights_only=False,
            )
            self._voice_cache[key] = prefilled_outputs

        cached = self._voice_cache[key]
        self._validate_cached_prompt(cached, key)
        return cached

    def _validate_cached_prompt(self, cached_prompt: Any, key: str) -> None:
        """Ensure cached prompt has required keys for streaming generation."""
        required_keys = ["lm", "tts_lm", "neg_lm", "neg_tts_lm"]
        if not isinstance(cached_prompt, dict):
            raise RuntimeError(f"Cached prompt for {key} is not a dict")
        missing = [k for k in required_keys if k not in cached_prompt]
        if missing:
            raise RuntimeError(f"Cached prompt for {key} missing keys: {', '.join(missing)}")

    def _get_voice_resources(self, requested_key: Optional[str]) -> Tuple[str, Any]:
        key = requested_key if requested_key and requested_key in self.voice_presets else self.default_voice_key
        if key is None:
            key = next(iter(self.voice_presets))
            self.default_voice_key = key
        prefilled_outputs = self._ensure_voice_cached(key)
        return key, prefilled_outputs

    def _apply_tokenizer_to_model(self, tokenizer, context: str) -> None:
        """Apply tokenizer to all likely model attributes used by generate()."""
        if tokenizer is None:
            raise RuntimeError("Processor tokenizer is None - cannot proceed")

        applied = []
        attrs = ["tokenizer", "_tokenizer", "text_tokenizer"]
        for attr in attrs:
            try:
                setattr(self.model, attr, tokenizer)
                self.model.__dict__[attr] = tokenizer
                applied.append(attr)
            except Exception as exc:
                print(f"Warning: could not set model.{attr}: {exc}")

        if hasattr(self.model, "config"):
            try:
                self.model.config.tokenizer = tokenizer
                applied.append("config.tokenizer")
            except Exception as exc:
                print(f"Warning: could not set model.config.tokenizer: {exc}")

        applied_str = ", ".join(applied) if applied else "none"
        print(f"Tokenizer applied to: {applied_str} ({context})")

    def _has_model_tokenizer(self) -> bool:
        """Return True if any known tokenizer attribute is set on the model."""
        attrs = ["tokenizer", "_tokenizer", "text_tokenizer"]
        for attr in attrs:
            if getattr(self.model, attr, None) is not None:
                return True
        if hasattr(self.model, "config") and getattr(self.model.config, "tokenizer", None) is not None:
            return True
        return False

    def set_steps(self, steps: int):
        """Configure number of DDPM inference steps."""
        self.model.set_ddpm_inference_steps(steps)

    async def generate_stream(
        self,
        text: str,
        cfg: float,
        steps: int,
        speaker: Optional[int] = None
    ) -> AsyncGenerator[bytes, None]:
        """Generate streaming audio from text.
        
        Yields PCM16 audio chunks (24kHz, mono, little-endian).
        
        Args:
            text: Input text to synthesize
            cfg: Classifier-free guidance scale
            steps: Number of diffusion steps
            speaker: Optional speaker ID (not used in this version)
            
        Yields:
            bytes: PCM16 audio chunks (~100ms each)
        """
        # Set steps for this generation
        self.set_steps(steps)
        
        # Process text input
        loop = asyncio.get_event_loop()
        voice_key, prefilled_outputs = self._get_voice_resources(None)

        # Run processing in executor (blocking operation)
        inputs = await loop.run_in_executor(
            self.executor,
            lambda: self.processor.process_input_with_cached_prompt(
                text=text.strip(),
                cached_prompt=prefilled_outputs,
                padding=True,
                return_tensors="pt",
                return_attention_mask=True,
            )
        )
        
        # Move inputs to device
        inputs = {k: v.to(self.model.device) if isinstance(v, torch.Tensor) else v 
                  for k, v in inputs.items()}
        
        # Generate audio in streaming mode
        chunk_size = 2400  # ~100ms at 24kHz
        
        with torch.no_grad():
            # Run generation in executor
            audio_array = await loop.run_in_executor(
                self.executor,
                lambda: self._generate_audio_sync(inputs, cfg, prefilled_outputs)
            )

            max_samples = int(self.sample_rate * self.max_audio_seconds)
            if max_samples > 0 and len(audio_array) > max_samples:
                print(
                    f"Warning: trimming audio from {len(audio_array)} to {max_samples} samples "
                    f"(max {self.max_audio_seconds:.1f}s)"
                )
                audio_array = audio_array[:max_samples]
            
            # Stream audio in chunks
            total_samples = len(audio_array)
            for start_idx in range(0, total_samples, chunk_size):
                end_idx = min(start_idx + chunk_size, total_samples)
                chunk = audio_array[start_idx:end_idx]
                
                # Convert to PCM16 bytes
                pcm16_chunk = self._to_pcm16(chunk)
                yield pcm16_chunk
                
                # Small delay to simulate streaming behavior
                await asyncio.sleep(0.01)
    
    def _generate_audio_sync(self, inputs: dict, cfg: float, prefilled_outputs: Any) -> np.ndarray:
        """Synchronous audio generation (runs in thread pool)."""
        # CRITICAL: Ensure model has tokenizer before generation
        # The model's generate() method accesses a tokenizer attribute internally.
        self._apply_tokenizer_to_model(self.processor.tokenizer, context="generate")
        if not self._has_model_tokenizer():
            raise RuntimeError("Model tokenizer is None - cannot generate audio")
        
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=None,
            cfg_scale=cfg,
            tokenizer=self.processor.tokenizer,
            generation_config={
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1.0,
            },
            audio_streamer=None,
            stop_check_fn=None,
            verbose=False,
            refresh_negative=False,
            all_prefilled_outputs=copy.deepcopy(prefilled_outputs),
        )
        
        # Extract audio from outputs
        if hasattr(outputs, "speech_outputs"):
            # VibeVoiceGenerationOutput with list per sample
            speech_outputs = outputs.speech_outputs or []
            if not speech_outputs:
                raise RuntimeError("No speech outputs returned from model")
            audio = speech_outputs[0]
            if audio is None:
                raise RuntimeError("Speech output is None for sample 0")
        elif hasattr(outputs, "audio"):
            audio = outputs.audio
        elif isinstance(outputs, dict) and "audio" in outputs:
            audio = outputs["audio"]
        else:
            # Fallback: assume outputs is the audio tensor
            audio = outputs
        
        # Convert to numpy array
        if isinstance(audio, torch.Tensor):
            if audio.dtype in (torch.bfloat16, torch.float16):
                audio = audio.float()
            audio = audio.cpu().numpy()
        if isinstance(audio, np.ndarray):
            audio = np.squeeze(audio)
            if audio.size == 0:
                raise RuntimeError("Empty audio array returned from model")
            if audio.dtype != np.float32:
                audio = audio.astype(np.float32, copy=False)
        
        # Ensure correct shape (flatten if needed)
        if audio.ndim > 1:
            audio = audio.flatten()
        
        return audio
    
    def _to_pcm16(self, audio: np.ndarray) -> bytes:
        """Convert float32 audio to PCM16 bytes.
        
        Args:
            audio: Float audio array (values in [-1, 1])
            
        Returns:
            bytes: PCM16 little-endian bytes
        """
        # Clip and scale to int16 range
        audio_clipped = np.clip(audio, -1.0, 1.0)
        audio_int16 = (audio_clipped * 32767).astype(np.int16)
        
        # Convert to little-endian bytes
        return audio_int16.tobytes()
    
    def get_sample_rate(self) -> int:
        """Get the output sample rate."""
        return self.sample_rate
