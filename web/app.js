/**
 * VibeVoice Realtime TTS Web Client
 * 
 * Handles WebSocket connection, audio streaming, and playback.
 */

class VibeVoiceClient {
    constructor() {
        this.ws = null;
        this.audioContext = null;
        this.audioQueue = [];
        this.isPlaying = false;
        this.startTime = null;
        this.firstChunkTime = null;
        this.backendTTFB = null;
        this.chunkCount = 0;
        this.sampleRate = 24000;
        
        // UI elements
        this.textInput = document.getElementById('textInput');
        this.cfgSlider = document.getElementById('cfgSlider');
        this.cfgValue = document.getElementById('cfgValue');
        this.stepsSlider = document.getElementById('stepsSlider');
        this.stepsValue = document.getElementById('stepsValue');
        this.generateBtn = document.getElementById('generateBtn');
        this.statusText = document.getElementById('statusText');
        this.progressText = document.getElementById('progressText');
        this.logContainer = document.getElementById('logContainer');
        
        // Metric displays
        this.metricFrontendTTFB = document.getElementById('metricFrontendTTFB');
        this.metricBackendTTFB = document.getElementById('metricBackendTTFB');
        this.metricTotalTime = document.getElementById('metricTotalTime');
        this.metricChunks = document.getElementById('metricChunks');
        this.metricBackendTotalTime = document.getElementById('metricBackendTotalTime');
        this.metricAudioDuration = document.getElementById('metricAudioDuration');
        this.metricBackendChunks = document.getElementById('metricBackendChunks');
        this.metricChunkInterval = document.getElementById('metricChunkInterval');
        
        // System info
        this.systemDevice = document.getElementById('systemDevice');
        this.systemCuda = document.getElementById('systemCuda');
        this.systemGpuName = document.getElementById('systemGpuName');
        this.systemGpuVram = document.getElementById('systemGpuVram');
        this.systemGpuMemUsed = document.getElementById('systemGpuMemUsed');
        this.systemGpuMemFree = document.getElementById('systemGpuMemFree');
        this.systemGpuMemAlloc = document.getElementById('systemGpuMemAlloc');
        this.systemProcRss = document.getElementById('systemProcRss');
        
        this.init();
        this.loadSystemInfo();
        setInterval(() => this.loadSystemInfo(), 5000);
    }
    
    init() {
        // Update slider values
        this.cfgSlider.addEventListener('input', (e) => {
            this.cfgValue.textContent = parseFloat(e.target.value).toFixed(1);
        });
        
        this.stepsSlider.addEventListener('input', (e) => {
            this.stepsValue.textContent = e.target.value;
        });
        
        // Generate button
        this.generateBtn.addEventListener('click', () => {
            this.generate();
        });
        
        // Initialize Audio Context on first user interaction
        document.addEventListener('click', () => {
            if (!this.audioContext) {
                this.initAudioContext();
            }
        }, { once: true });
        
        this.log('Client initialized. Ready to generate speech.', 'info');
    }
    
    initAudioContext() {
        this.audioContext = new (window.AudioContext || window.webkitAudioContext)({
            sampleRate: this.sampleRate
        });
        this.log(`Audio context initialized at ${this.sampleRate}Hz`, 'info');
    }
    
    async generate() {
        const text = this.textInput.value.trim();
        if (!text) {
            this.log('Please enter text to synthesize', 'error');
            return;
        }
        
        if (!this.audioContext) {
            this.initAudioContext();
        }
        
        if (this.audioContext && this.audioContext.state === 'suspended') {
            try {
                await this.audioContext.resume();
                this.log('Audio context resumed for playback', 'info');
            } catch (err) {
                this.log(`Failed to resume audio context: ${err}`, 'error');
            }
        }
        
        const cfg = parseFloat(this.cfgSlider.value);
        const steps = parseInt(this.stepsSlider.value);
        
        this.log(`Starting generation: CFG=${cfg}, Steps=${steps}`, 'info');
        this.log(`Text: "${text.substring(0, 50)}${text.length > 50 ? '...' : ''}"`, 'info');
        
        // Reset metrics
        this.chunkCount = 0;
        this.firstChunkTime = null;
        this.backendTTFB = null;
        this.metricFrontendTTFB.textContent = '-';
        this.metricBackendTTFB.textContent = '-';
        this.metricTotalTime.textContent = '-';
        this.metricChunks.textContent = '-';
        this.metricBackendTotalTime.textContent = '-';
        this.metricAudioDuration.textContent = '-';
        this.metricBackendChunks.textContent = '-';
        this.metricChunkInterval.textContent = '-';
        this.lastChunkTime = null;
        this.totalChunkInterval = 0;
        
        // Disable button
        this.generateBtn.disabled = true;
        this.statusText.textContent = 'Connecting...';
        this.progressText.textContent = 'Initializing';
        
        try {
            await this.connectAndStream(text, cfg, steps);
        } catch (error) {
            this.log(`Error: ${error.message}`, 'error');
            this.statusText.textContent = 'Error';
            this.progressText.textContent = error.message;
        } finally {
            this.generateBtn.disabled = false;
        }
    }
    
    async connectAndStream(text, cfg, steps) {
        return new Promise((resolve, reject) => {
            const wsUrl = `ws://${window.location.hostname}:8000/ws/tts`;
            this.log(`Connecting to ${wsUrl}`, 'info');
            
            this.ws = new WebSocket(wsUrl);
            this.ws.binaryType = 'arraybuffer';
            this.startTime = performance.now();
            
            this.ws.onopen = () => {
                this.log('WebSocket connected', 'success');
                this.statusText.textContent = 'Connected';
                this.progressText.textContent = 'Sending request';
                
                // Send configuration
                const config = { text, cfg, steps };
                this.ws.send(JSON.stringify(config));
                this.log(`Sent config: ${JSON.stringify(config)}`, 'info');
            };
            
            this.ws.onmessage = async (event) => {
                if (typeof event.data === 'string') {
                    // JSON control event
                    const message = JSON.parse(event.data);
                    this.handleControlEvent(message);
                } else {
                    // Binary audio chunk
                    await this.handleAudioChunk(event.data);
                }
            };
            
            this.ws.onerror = (error) => {
                this.log(`WebSocket error: ${error}`, 'error');
                reject(new Error('WebSocket connection failed'));
            };
            
            this.ws.onclose = () => {
                this.log('WebSocket closed', 'info');
                this.statusText.textContent = 'Completed';
                this.progressText.textContent = 'Done';
                
                // Update final metrics
                if (this.startTime) {
                    const totalTime = (performance.now() - this.startTime) / 1000;
                    this.metricTotalTime.textContent = totalTime.toFixed(2);
                }
                
                resolve();
            };
        });
    }
    
    handleControlEvent(event) {
        const eventType = event.event;
        
        switch (eventType) {
            case 'backend_received':
                this.log(`Backend received request (ID: ${event.request_id})`, 'success');
                this.statusText.textContent = 'Generating...';
                this.progressText.textContent = 'Waiting for first chunk';
                this.sampleRate = event.sample_rate || 24000;
                break;
                
            case 'backend_first_chunk':
                this.firstChunkTime = performance.now();
                const frontendTTFB = this.firstChunkTime - this.startTime;
                this.metricFrontendTTFB.textContent = frontendTTFB.toFixed(0);
                
                if (event.ttfb) {
                    this.backendTTFB = event.ttfb * 1000; // Convert to ms
                    this.metricBackendTTFB.textContent = this.backendTTFB.toFixed(0);
                }
                
                this.log(`First chunk received! Frontend TTFB: ${frontendTTFB.toFixed(0)}ms`, 'success');
                this.statusText.textContent = 'Streaming';
                this.progressText.textContent = 'Receiving audio';
                break;
                
            case 'backend_finished':
                const totalTime = event.total_time || 0;
                const totalChunks = event.total_chunks || 0;
                const duration = event.duration_seconds || 0;
                
                this.log(`Generation finished: ${totalChunks} chunks, ${duration.toFixed(2)}s audio`, 'success');
                this.progressText.textContent = `Completed: ${totalChunks} chunks`;
                
                if (totalTime > 0) {
                    this.metricBackendTotalTime.textContent = totalTime.toFixed(2);
                }
                if (duration > 0) {
                    this.metricAudioDuration.textContent = duration.toFixed(2);
                }
                if (totalChunks > 0) {
                    this.metricBackendChunks.textContent = totalChunks;
                }
                break;
                
            case 'error':
                this.log(`Backend error: ${event.message}`, 'error');
                this.statusText.textContent = 'Error';
                this.progressText.textContent = event.message;
                break;
                
            default:
                this.log(`Unknown event: ${eventType}`, 'info');
        }
    }
    
    async handleAudioChunk(arrayBuffer) {
        let buffer = arrayBuffer;
        if (arrayBuffer instanceof Blob) {
            buffer = await arrayBuffer.arrayBuffer();
        }
        this.chunkCount++;
        this.metricChunks.textContent = this.chunkCount;
        
        const now = performance.now();
        if (this.lastChunkTime) {
            this.totalChunkInterval += (now - this.lastChunkTime);
            const avgInterval = this.totalChunkInterval / (this.chunkCount - 1);
            this.metricChunkInterval.textContent = avgInterval.toFixed(0);
        }
        this.lastChunkTime = now;
        
        // Convert PCM16 ArrayBuffer to Float32Array
        const pcm16 = new Int16Array(buffer);
        const float32 = new Float32Array(pcm16.length);
        
        for (let i = 0; i < pcm16.length; i++) {
            float32[i] = pcm16[i] / 32768.0;
        }
        
        // Create AudioBuffer
        const audioBuffer = this.audioContext.createBuffer(
            1, // mono
            float32.length,
            this.sampleRate
        );
        
        audioBuffer.getChannelData(0).set(float32);
        
        // Add to queue and start playback if not already playing
        this.audioQueue.push(audioBuffer);
        
        if (!this.isPlaying) {
            this.startPlayback();
        }
    }
    
    startPlayback() {
        if (this.audioQueue.length === 0 || this.isPlaying) {
            return;
        }
        
        if (this.audioContext && this.audioContext.state === 'suspended') {
            this.audioContext.resume();
        }

        this.isPlaying = true;
        this.log('Started audio playback', 'success');
        this.playNextChunk();
    }
    
    playNextChunk() {
        if (this.audioQueue.length === 0) {
            this.isPlaying = false;
            this.log('Audio playback completed', 'success');
            return;
        }
        
        const audioBuffer = this.audioQueue.shift();
        const source = this.audioContext.createBufferSource();
        source.buffer = audioBuffer;
        source.connect(this.audioContext.destination);
        
        source.onended = () => {
            this.playNextChunk();
        };
        
        source.start();
    }
    
    log(message, type = 'info') {
        const timestamp = new Date().toLocaleTimeString();
        const entry = document.createElement('div');
        entry.className = `log-entry ${type}`;
        entry.innerHTML = `<span class="log-timestamp">[${timestamp}]</span>${message}`;
        
        this.logContainer.appendChild(entry);
        this.logContainer.scrollTop = this.logContainer.scrollHeight;
        
        console.log(`[${type.toUpperCase()}] ${message}`);
    }

    async loadSystemInfo() {
        try {
            const res = await fetch('/health');
            const data = await res.json();
            this.systemDevice.textContent = data.device || '-';
            this.systemCuda.textContent = data.cuda_available ? 'available' : 'not available';
            this.systemGpuName.textContent = data.gpu_name || '-';
            this.systemGpuVram.textContent = data.gpu_vram_gb ? `${data.gpu_vram_gb} GB` : '-';
            this.systemGpuMemUsed.textContent = data.gpu_mem_used_gb != null ? `${data.gpu_mem_used_gb} GB` : '-';
            this.systemGpuMemFree.textContent = data.gpu_mem_free_gb != null ? `${data.gpu_mem_free_gb} GB` : '-';
            if (data.gpu_mem_allocated_mb != null && data.gpu_mem_reserved_mb != null) {
                this.systemGpuMemAlloc.textContent = `${data.gpu_mem_allocated_mb} / ${data.gpu_mem_reserved_mb} MB`;
            } else {
                this.systemGpuMemAlloc.textContent = '-';
            }
            this.systemProcRss.textContent = data.proc_rss_mb != null ? `${data.proc_rss_mb} MB` : '-';
        } catch (err) {
            this.log(`Failed to load system info: ${err}`, 'error');
        }
    }
}

// Initialize client when page loads
let client;
window.addEventListener('DOMContentLoaded', () => {
    client = new VibeVoiceClient();
});
