# ClearVoice AI

Video and audio speech enhancement application written in **Python 3** (standard library only for the web server, task store, DSP engine, integrity analysis, HTML rendering, and ZIP export). It removes background noise, electrical hum, fan/AC disturbance, and room rumble while strictly preserving the speaker's natural voice.

## Project Structure & Module Boundaries

```text
ClearVoice-AI/
├── app.py                              # Thin entrypoint: loads config, wires dependencies, starts server
├── clearvoice/
│   ├── __init__.py                     # Package metadata & version
│   ├── config.py                       # Typed frozen dataclasses + `.env` loader + format/preset helpers
│   ├── models.py                       # Shared domain dataclasses (`Task`, `TaskMetrics`, `IntegrityReport`, `TaskFilters`)
│   ├── store.py                        # `MediaStorage` (confined paths) & `TaskRepository` (atomic `tasks.json`)
│   ├── portable_app.py                 # Isolated ZIP packager for the offline portable app
│   ├── portable_assets/
│   │   └── index.html                  # Standalone offline HTML/JS DSP studio packed into the ZIP
│   ├── services/
│   │   ├── task_service.py             # Task creation, aggressiveness clamping, filtering, stop/retry/delete
│   │   ├── upload_service.py           # Streaming multipart parser & thread-safe chunked upload sessions
│   │   └── media_service.py            # Media asset lookup, filename sanitization, HTTP Range math, static confinement
│   ├── pipeline/
│   │   ├── ffmpeg_utils.py             # FFmpeg/FFprobe wrapper (`shell=False`), PCM decode, remux, MP3 encode
│   │   ├── neural_denoiser.py          # GTCRN ONNX denoiser (Python `sherpa_onnx` or Node worker bridge)
│   │   ├── denoise_engine.py           # Pure-Python DSP: Radix-2 FFT, hum notch, MMSE-LSA fallback, VAD, mastering
│   │   ├── integrity.py                # Before/after noise floor drop, band deltas, pitch agreement, waveforms
│   │   └── task_executor.py            # Background daemon-thread orchestrator with cooperative stop checkpoints
│   └── web/
│       ├── router.py                   # Minimal declarative regex router & `RequestContext` wrapper
│       ├── handlers.py                 # Thin route handlers wired to services via `AppContainer`
│       ├── http_handler.py             # `BaseHTTPRequestHandler` adapter + `ClearVoiceServer`
│       └── templates/
│           ├── __init__.py             # Auto-escaping `TemplateRenderer` & `PageViews` view helpers
│           ├── layout.html             # Shared shell, navigation bar, toast/error alerts
│           ├── upload.html             # Home upload form & active/recent jobs
│           ├── processing.html         # Live 5-stage progress view
│           ├── result.html             # Side-by-side player, downloads & integrity report
│           ├── library.html            # Searchable, filterable, sortable recordings library
│           └── offline.html            # Client-side offline studio page
├── scripts/
│   └── gtcrn_worker.mjs                # Small bridge to run bundled `sherpa-onnx-node` when Python `sherpa_onnx` isn't installed
├── models/
│   └── gtcrn_simple.onnx               # GTCRN neural speech denoising model (16 kHz)
├── public/                             # Static CSS, PWA manifest, icons, service worker, client UI script
├── requirements.txt                    # Notes zero required pip packages + optional `sherpa-onnx`
└── media/                              # Uploaded inputs, thumbnails, working WAVs, cleaned outputs, `tasks.json`
```

## End-to-End Data Flow

```text
Upload (Direct multipart or chunked /api/upload/*)
  └─▶ web/handlers.py ──▶ services/UploadService (streams bytes directly to media/uploads/)
        └─▶ services/TaskService (validates preset, builds typed Task)
              ├─▶ store/TaskRepository (atomic temp-file + os.replace to media/tasks.json)
              └─▶ pipeline/TaskPipelineRunner.enqueue(task_id) (daemon thread)
                    ├─ 1. DECODE:    FfmpegMediaClient.probe() + thumbnail + 16 kHz mono WAV
                    ├─ 2. PROFILING: Rumble high-pass, Goertzel 50/60 Hz hum notch, noise floor
                    ├─ 3. DENOISE:   GTCRN neural denoiser (or MMSE-LSA DSP fallback) + VAD + mastering
                    ├─ 4. INTEGRITY: integrity.measure_quality() -> typed IntegrityReport
                    └─ 5. PACKAGING: Lossless video remux (-c:v copy) or 128 kbps MP3 encode
                          └─▶ store/TaskRepository updates status=COMPLETED, metrics, output paths
                                └─▶ web/handlers.py serves /result/<id>/, /library/, and
                                    Range-capable (206/416) streams via services/MediaService
```

## Key Design Trade-Offs (Interview Notes)

1. **Python Standard Library vs. Flask/FastAPI**
   - *Choice*: `http.server.ThreadingHTTPServer` + a tiny declarative `Router` (`clearvoice/web/router.py`).
   - *Why*: Zero required external dependencies, instant startup, and full visibility into multipart streaming, HTTP `Range` parsing, and headers.
   - *Trade-off*: No built-in ASGI async I/O, automatic OpenAPI docs, or WSGI production hardening. Under heavy concurrent load, swap `http_handler.py` for FastAPI/Gunicorn while reusing `services/`, `pipeline/`, and `store.py` untouched.

2. **Atomic JSON (`tasks.json`) vs. SQLite / PostgreSQL**
   - *Choice*: In-memory dict guarded by `threading.RLock`, flushed via write-to-temp-file + `os.replace()`.
   - *Why*: Human-inspectable state, zero DB setup, crash-safe writes, and automatic startup recovery (jobs left `PENDING`/`PROCESSING` across restarts are marked `FAILED` for one-click retry).
   - *Trade-off*: Single-process only and rewrites the whole list on each update; fine for personal/small libraries, but larger deployments should implement the same `TaskRepository` interface on SQLite or Postgres.

3. **Background Daemon Threads vs. Celery / Redis**
   - *Choice*: One daemon thread per job spawned by `TaskPipelineRunner.enqueue()` with cooperative stop checks (`stop_requested`).
   - *Why*: Keeps local execution self-contained with zero broker infrastructure, while subprocess calls poll `check_stop` so users can cancel mid-flight.
   - *Trade-off*: No horizontal worker scaling, rate limiting, or durable job queue across crashes.

4. **Hybrid Neural + Pure-Python DSP Pipeline**
   - *Choice*: `NeuralDenoiser` tries Python `sherpa_onnx`, then the bundled `scripts/gtcrn_worker.mjs` bridge, and falls back gracefully to pure-Python Minimum-Statistics + MMSE-LSA spectral estimation if neither is available.
   - *Why*: Guarantees the app still enhances audio cleanly even on minimal environments without native ONNX wheels.

5. **Explicit Dependency Injection & Centralized Config**
   - *Choice*: `load_settings()` in `config.py` is the only place reading `os.environ` or `.env`. Every layer receives immutable settings and collaborator instances via `__init__` (wired once in `app.py`).
   - *Why*: Makes unit testing easy (inject temp dirs, fake repositories, or custom settings) and prevents hidden global coupling.

## Running Locally

```bash
python3 app.py
```

By default the server listens on `http://0.0.0.0:3000`. Configure via `.env` or environment variables listed in `.env.example` (`PORT`, `HOST`, `MAX_UPLOAD_BYTES`, `MEDIA_ROOT`, `GTCRN_MODEL_PATH`, `FFMPEG_PATH`, `FFPROBE_PATH`).

Optional: install `sherpa-onnx` locally (`pip install sherpa-onnx`) to run the GTCRN ONNX model directly in Python without Node.