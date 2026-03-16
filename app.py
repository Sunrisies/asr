import os
import sys
import uuid
import time
import shutil
import asyncio
import queue
import threading
from pathlib import Path
from typing import Optional
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).parent))

try:
    from transcriber import WhisperTranscriber, TranscriptionSegment, TranscriptionResult
except ImportError as e:
    print(f"Error importing transcriber: {e}")
    raise

# 配置
BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
STATIC_DIR = BASE_DIR / "static"
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB
ALLOWED_EXTENSIONS = {'.mp3', '.mp4', '.wav', '.m4a', '.flac', '.ogg', '.webm', '.mov', '.mkv'}

# 全局状态
transcriber: Optional[WhisperTranscriber] = None
active_jobs = {}

def get_model_config():
    """强制使用CPU模式"""
    model_path = os.getenv("WHISPER_MODEL", "./dir")
    
    print("⚙️ 强制使用 CPU 模式（int8量化）")
    print("   - 设备: CPU")
    print("   - 计算类型: int8 (量化)")
    print(f"   - CPU核心数: {os.cpu_count()}")
    
    # 注意：WhisperTranscriber 可能不支持 cpu_threads 参数
    # 只传递它支持的参数
    return {
        "model_path": model_path,
        "device": "cpu",
        "compute_type": "int8"  # CPU使用int8以获得最佳性能
        # 移除不支持的参数：cpu_threads 和 num_workers
    }

@asynccontextmanager
async def lifespan(app: FastAPI):
    global transcriber
    print("🚀 Starting Whisper Web Service (CPU Mode)...")
    
    UPLOAD_DIR.mkdir(exist_ok=True)
    STATIC_DIR.mkdir(exist_ok=True)
    
    if not (STATIC_DIR / "index.html").exists():
        create_placeholder_page()
    
    config = get_model_config()
    
    try:
        transcriber = WhisperTranscriber(**config)
        print("✅ 模型加载成功 (CPU模式)")
        print("   - 如需修改模型路径，请设置环境变量 WHISPER_MODEL")
        print(f"   - 当前模型路径: {config['model_path']}")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print("   - 请确保模型文件存在于指定路径")
        print("   - 或检查内存是否充足")
        raise
    
    yield
    
    print("🧹 清理临时文件...")
    shutil.rmtree(UPLOAD_DIR, ignore_errors=True)

def create_placeholder_page():
    html_content = """<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>Whisper ASR Service (CPU Mode)</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; 
            max-width: 900px; 
            margin: 0 auto; 
            padding: 20px;
            background: linear-gradient(135deg, #4a5568 0%, #2d3748 100%);
            min-height: 100vh;
        }
        .container { background: white; border-radius: 16px; padding: 30px; box-shadow: 0 10px 40px rgba(0,0,0,0.1); }
        h1 { color: #333; margin-bottom: 10px; }
        .subtitle { color: #666; margin-bottom: 20px; }
        .cpu-badge {
            display: inline-block;
            background: #4299e1;
            color: white;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.9em;
            font-weight: 500;
            margin-left: 10px;
        }
        .upload { 
            border: 3px dashed #cbd5e0; 
            border-radius: 12px; 
            padding: 40px; 
            text-align: center; 
            transition: all 0.3s;
            cursor: pointer;
        }
        .upload:hover { border-color: #4299e1; background: #f7fafc; }
        .upload input[type="file"] { display: none; }
        .upload-icon { font-size: 48px; margin-bottom: 15px; }
        .btn { 
            background: #4299e1; 
            color: white; 
            padding: 12px 30px; 
            border: none; 
            border-radius: 8px; 
            cursor: pointer;
            font-size: 16px;
            margin-top: 15px;
        }
        .btn:hover { background: #3182ce; }
        .btn:disabled { opacity: 0.6; cursor: not-allowed; }
        #progress-container { display: none; margin-top: 20px; }
        .progress-bar { 
            width: 100%; 
            height: 8px; 
            background: #e2e8f0; 
            border-radius: 4px; 
            overflow: hidden;
            margin: 10px 0;
        }
        .progress-fill { 
            height: 100%; 
            background: linear-gradient(90deg, #4299e1 0%, #667eea 100%); 
            width: 0%; 
            transition: width 0.3s;
        }
        .stats { 
            display: grid; 
            grid-template-columns: repeat(3, 1fr); 
            gap: 15px; 
            margin: 15px 0;
        }
        .stat-box { background: #f7fafc; padding: 15px; border-radius: 8px; text-align: center; }
        .stat-value { font-size: 1.5em; font-weight: bold; color: #4299e1; }
        .stat-label { color: #718096; font-size: 0.9em; margin-top: 5px; }
        #preview { 
            max-height: 300px; 
            overflow-y: auto; 
            border: 1px solid #e2e8f0; 
            border-radius: 8px;
            margin-top: 15px;
            padding: 10px;
            background: #f7fafc;
        }
        .segment { padding: 8px; border-bottom: 1px solid #e2e8f0; display: flex; gap: 10px; }
        .segment:last-child { border-bottom: none; }
        .time { color: #4299e1; font-weight: 600; min-width: 100px; font-size: 0.85em; }
        .text { color: #2d3748; flex: 1; }
        .status-log { 
            background: #1a202c; 
            color: #48bb78; 
            padding: 10px; 
            border-radius: 8px; 
            font-family: monospace;
            font-size: 0.85em;
            margin-top: 10px;
            max-height: 150px;
            overflow-y: auto;
        }
        .error { color: #fc8181; }
        .info { color: #63b3ed; }
        .warning { color: #ecc94b; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎙️ Whisper ASR 
            <span class="cpu-badge">CPU Mode</span>
        </h1>
        <p class="subtitle">语音识别服务 (CPU优化版 - int8量化)</p>
        
        <div class="upload" onclick="document.getElementById('file-input').click()">
            <input type="file" id="file-input" accept="audio/*,video/*" onchange="handleFile(this.files[0])">
            <div class="upload-icon">📁</div>
            <div>点击或拖拽上传音频/视频文件</div>
            <div style="color: #718096; font-size: 0.9em; margin-top: 8px;">支持 MP3, MP4, WAV, M4A 等格式 (最大 500MB)</div>
            <div style="color: #4299e1; font-size: 0.85em; margin-top: 5px;">⚡ CPU模式 (处理速度取决于CPU性能)</div>
        </div>
        
        <div id="file-info" style="display: none; margin-top: 15px; padding: 15px; background: #edf2f7; border-radius: 8px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <strong id="filename"></strong>
                    <div id="filesize" style="color: #718096; font-size: 0.9em;"></div>
                </div>
                <button class="btn" id="start-btn" onclick="startTranscription()">开始转录</button>
            </div>
        </div>
        
        <div id="progress-container">
            <div style="display: flex; justify-content: space-between; margin-bottom: 5px;">
                <span id="status-text">准备中...</span>
                <span id="percent">0%</span>
            </div>
            <div class="progress-bar"><div class="progress-fill" id="progress-bar"></div></div>
            
            <div class="stats" id="stats-box" style="display: none;">
                <div class="stat-box">
                    <div class="stat-value" id="stat-lang">-</div>
                    <div class="stat-label">检测语言</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="stat-duration">-</div>
                    <div class="stat-label">音频时长</div>
                </div>
                <div class="stat-box">
                    <div class="stat-value" id="stat-speed">-</div>
                    <div class="stat-label">实时倍数</div>
                </div>
            </div>
            
            <div class="status-log" id="status-log"></div>
            <div id="preview"></div>
        </div>
    </div>
    
    <script>
        let currentFile = null;
        let ws = null;
        
        function formatTime(s) {
            if (!s) return '0:00';
            const m = Math.floor(s / 60);
            const sec = Math.floor(s % 60);
            return m + ':' + sec.toString().padStart(2, '0');
        }
        
        function formatFileSize(bytes) {
            if (bytes === 0) return '0 Bytes';
            const k = 1024;
            const sizes = ['Bytes', 'KB', 'MB', 'GB'];
            const i = Math.floor(Math.log(bytes) / Math.log(k));
            return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
        }
        
        function handleFile(file) {
            if (!file) return;
            currentFile = file;
            document.getElementById('filename').textContent = file.name;
            document.getElementById('filesize').textContent = formatFileSize(file.size);
            document.getElementById('file-info').style.display = 'block';
        }
        
        function log(msg, type = 'normal') {
            const div = document.createElement('div');
            div.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
            if (type === 'error') div.className = 'error';
            if (type === 'info') div.className = 'info';
            if (type === 'warning') div.className = 'warning';
            document.getElementById('status-log').appendChild(div);
            document.getElementById('status-log').scrollTop = document.getElementById('status-log').scrollHeight;
        }
        
        async function startTranscription() {
            if (!currentFile) return;
            
            const btn = document.getElementById('start-btn');
            btn.disabled = true;
            btn.textContent = '上传中...';
            
            const form = new FormData();
            form.append('file', currentFile);
            
            try {
                const res = await fetch('/upload', {method: 'POST', body: form});
                const data = await res.json();
                
                if (!res.ok) throw new Error(data.detail || '上传失败');
                
                document.getElementById('progress-container').style.display = 'block';
                document.getElementById('stats-box').style.display = 'grid';
                log('上传完成，连接 WebSocket...', 'info');
                log('CPU模式 - 处理速度取决于音频时长和CPU性能', 'warning');
                
                connectWebSocket(data.job_id);
                
            } catch (err) {
                log('错误: ' + err.message, 'error');
                btn.disabled = false;
                btn.textContent = '开始转录';
            }
        }
        
        function connectWebSocket(jobId) {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(`${protocol}//${window.location.host}/ws/${jobId}`);
            
            ws.onopen = () => log('WebSocket 已连接', 'info');
            
            ws.onmessage = (e) => {
                const msg = JSON.parse(e.data);
                console.log('Received:', msg);
                
                switch(msg.type) {
                    case 'start':
                        log(`音频时长: ${formatTime(msg.data.duration)}`);
                        document.getElementById('stat-duration').textContent = formatTime(msg.data.duration);
                        document.getElementById('status-text').textContent = '转录中...';
                        break;
                        
                    case 'info':
                        log(`检测到语言: ${msg.data.language} (置信度: ${(msg.data.probability*100).toFixed(1)}%)`, 'info');
                        document.getElementById('stat-lang').textContent = msg.data.language.toUpperCase();
                        break;
                        
                    case 'progress':
                        const pct = msg.data.total > 0 ? (msg.data.current / msg.data.total * 100).toFixed(1) : 0;
                        document.getElementById('progress-bar').style.width = pct + '%';
                        document.getElementById('percent').textContent = pct + '%';
                        break;
                        
                    case 'segment':
                        const preview = document.getElementById('preview');
                        const div = document.createElement('div');
                        div.className = 'segment';
                        div.innerHTML = `<span class="time">[${formatTime(msg.data.start)}]</span><span class="text">${escapeHtml(msg.data.text)}</span>`;
                        preview.appendChild(div);
                        preview.scrollTop = preview.scrollHeight;
                        break;
                        
                    case 'complete':
                        document.getElementById('status-text').textContent = '完成';
                        document.getElementById('progress-bar').style.width = '100%';
                        document.getElementById('percent').textContent = '100%';
                        document.getElementById('stat-speed').textContent = msg.data.realtime_factor.toFixed(2) + 'x';
                        log(`✅ 转录完成！耗时: ${msg.data.processing_time.toFixed(2)}秒`, 'info');
                        
                        // 显示下载按钮
                        showDownloadButtons(jobId);
                        ws.close();
                        break;
                        
                    case 'error':
                        log('❌ 错误: ' + msg.data, 'error');
                        document.getElementById('status-text').textContent = '出错';
                        ws.close();
                        break;
                }
            };
            
            ws.onerror = (e) => log('WebSocket 错误', 'error');
        }
        
        function showDownloadButtons(jobId) {
            const container = document.getElementById('preview');
            const div = document.createElement('div');
            div.style.marginTop = '20px';
            div.innerHTML = '<h4>下载字幕文件:</h4>';
            
            const formats = [
                {id: 'srt', name: 'SRT 字幕'},
                {id: 'ass', name: 'ASS 字幕'},
                {id: 'lrc', name: 'LRC 歌词'},
                {id: 'txt', name: '纯文本'},
                {id: 'json', name: 'JSON'}
            ];
            
            formats.forEach(fmt => {
                const btn = document.createElement('a');
                btn.href = `/download/${jobId}/${fmt.id}`;
                btn.className = 'btn';
                btn.style.marginRight = '10px';
                btn.style.textDecoration = 'none';
                btn.download = '';
                btn.textContent = fmt.name;
                div.appendChild(btn);
            });
            
            container.appendChild(div);
        }
        
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        // 拖拽上传
        document.addEventListener('dragover', (e) => e.preventDefault());
        document.addEventListener('drop', (e) => {
            e.preventDefault();
            const files = e.dataTransfer.files;
            if (files.length) handleFile(files[0]);
        });
    </script>
</body>
</html>"""
    
    STATIC_DIR.mkdir(exist_ok=True)
    (STATIC_DIR / "index.html").write_text(html_content, encoding="utf-8")

app = FastAPI(
    title="Whisper ASR Service (CPU Mode)",
    description="High-performance speech recognition with Faster-Whisper (CPU optimized)",
    version="0.1.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", response_class=HTMLResponse)
async def root():
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)
    return HTMLResponse("<h1>Whisper ASR Service (CPU Mode)</h1>")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format: {ext}")
    
    job_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{job_id}{ext}"
    
    size = 0
    try:
        with open(file_path, "wb") as f:
            while chunk := await file.read(8192):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    file_path.unlink(missing_ok=True)
                    raise HTTPException(400, f"File too large: >500MB")
                f.write(chunk)
    except Exception as e:
        file_path.unlink(missing_ok=True)
        raise HTTPException(500, f"Save failed: {str(e)}")
    
    active_jobs[job_id] = {
        "status": "pending",
        "filename": file.filename,
        "file_path": str(file_path),
        "size": size,
        "result": None,
        "error": None,
        "created_at": datetime.now().isoformat()
    }
    
    return {
        "job_id": job_id,
        "filename": file.filename,
        "size": size,
        "status": "pending"
    }

@app.websocket("/ws/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    await websocket.accept()
    
    if job_id not in active_jobs:
        await websocket.send_json({"type": "error", "message": "Job not found"})
        await websocket.close()
        return
    
    job = active_jobs[job_id]
    
    if job["status"] == "completed":
        result = job["result"]
        await websocket.send_json({
            "type": "complete",
            "data": {
                "language": result.language,
                "duration": result.duration,
                "processing_time": result.processing_time,
                "realtime_factor": result.realtime_factor,
                "segments_count": len(result.segments)
            }
        })
        await websocket.close()
        return
    
    if job["status"] == "error":
        await websocket.send_json({"type": "error", "message": job["error"]})
        await websocket.close()
        return
    
    job["status"] = "processing"
    
    try:
        message_queue = queue.Queue()
        
        # 在后台线程启动转录
        worker_thread = threading.Thread(
            target=transcriber.transcribe_with_queue,
            args=(job["file_path"], message_queue)
        )
        worker_thread.start()
        
        all_segments = []
        start_time = time.time()
        
        while True:
            try:
                msg_type, data = message_queue.get(timeout=0.05)
                if msg_type == 'done':
                    processing_time = time.time() - start_time
                    
                    # data['segments'] 已经是字典列表，直接转换为对象
                    segments = [
                        TranscriptionSegment(start=s['start'], end=s['end'], text=s['text'])
                        for s in data['segments']
                    ]
                    
                    result = TranscriptionResult(
                        language=data['language'],
                        language_probability=data['language_probability'],
                        duration=data['duration'],
                        segments=segments,
                        processing_time=processing_time,
                        realtime_factor=data['duration'] / processing_time if processing_time > 0 else 0
                    )
                    
                    job["status"] = "completed"
                    job["result"] = result
                    
                    await websocket.send_json({
                        "type": "complete",
                        "data": {
                            "language": result.language,
                            "language_probability": result.language_probability,
                            "duration": result.duration,
                            "processing_time": result.processing_time,
                            "realtime_factor": result.realtime_factor,
                            "segments_count": len(result.segments)
                        }
                    })
                    break

                elif msg_type == 'error':
                    raise Exception(data)
                    
                else:
                    await websocket.send_json({
                        "type": msg_type,
                        "data": data,
                        "timestamp": time.time()
                    })
                    
                    if msg_type == 'segment':
                        all_segments.append(data)
            
            except queue.Empty:
                if not worker_thread.is_alive() and message_queue.empty():
                    break
                await asyncio.sleep(0.005)
                continue
        
        worker_thread.join()
        
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)
        await websocket.send_json({"type": "error", "message": str(e)})
    
    await websocket.close()

@app.get("/download/{job_id}/{format}")
async def download_result(job_id: str, format: str):
    if job_id not in active_jobs:
        raise HTTPException(404, "Job not found")
    
    job = active_jobs[job_id]
    if job["status"] != "completed":
        raise HTTPException(400, "Not completed")
    
    result = job["result"]
    original_name = Path(job["filename"]).stem
    
    generators = {
        "srt": (transcriber.generate_srt, "text/plain", ".srt"),
        "ass": (transcriber.generate_ass, "text/plain", ".ass"),
        "lrc": (transcriber.generate_lrc, "text/plain", ".lrc"),
        "txt": (transcriber.generate_txt, "text/plain", ".txt"),
    }
    
    if format == "json":
        import json
        content = json.dumps({
            "language": result.language,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in result.segments]
        }, ensure_ascii=False, indent=2)
        media_type = "application/json"
        filename = f"{original_name}.json"
    elif format in generators:
        gen_func, media_type, ext = generators[format]
        content = gen_func(result.segments)
        filename = f"{original_name}{ext}"
    else:
        raise HTTPException(400, f"Unsupported format: {format}")
    
    temp_path = UPLOAD_DIR / f"{job_id}_{format}"
    temp_path.write_text(content, encoding="utf-8")
    
    return FileResponse(temp_path, media_type=media_type, filename=filename)

if __name__ == "__main__":
    import uvicorn
    print("="*50)
    print("🚀 Whisper ASR Service (CPU Mode)")
    print("="*50)
    print(f"📊 CPU核心数: {os.cpu_count()}")
    print(f"📁 上传目录: {UPLOAD_DIR}")
    print(f"📁 静态文件: {STATIC_DIR}")
    print("="*50)
    print("🌐 访问地址: http://localhost:8000")
    print("="*50)
    uvicorn.run(app, host="0.0.0.0", port=8000)