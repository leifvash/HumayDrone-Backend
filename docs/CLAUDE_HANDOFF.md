# HumayDrone-Backend (`cloud-backend`) — Claude Code Handoff

> **Accuracy Legend:** Statements are tagged as **[Verified]** (directly inspected in files/git/command output), **[Conversation]** (reported in Antigravity transcripts), or **[Inferred]** (reasonable technical deduction).

---

## 1. Repository Identity & Folder Relationship

- **Repository root:** `C:\Users\Aaron\StudioProjects\HumayDrone\cloud-backend` **[Verified]**
  - **Git remote:** `origin` → `https://github.com/leifvash/HumayDrone-Backend.git` **[Verified]**
  - **Current branch:** `master` (HEAD `6b088f4`, with **uncommitted** 2026-11-30 Grid Tiler refactor changes ready to commit) **[Verified]**.
- **Nesting & Sibling Relationships:**
  - `cloud-backend/` is a **nested standalone git repository** inside `C:\Users\Aaron\StudioProjects\HumayDrone` (`LloydJab/HumayDrone.git`), which also has older `cloud-backend/*` paths in its outer index **[Verified]**. **Always run backend `git add`/`commit`/`push` inside `cloud-backend/`** because Render deploys from `leifvash/HumayDrone-Backend.git` (`master`) **[Conversation]**.
  - **Client UI:** `C:\Users\Aaron\StudioProjects\HumayDrone-Web\HUMAYDRONEWebApplicationUI` (`rjcosep123/HUMAYDRONEWebApplicationUI.git`) consumes this API via `VITE_BACKEND_URL`.
  - **Android Client & ML Training:** `C:\Users\Aaron\StudioProjects\HumayDrone` (`SampleCode-V5/`, `ml-training/`).

---

## 2. Purpose, Users & Production Constraints

- **Purpose:** Django REST Framework + PyTorch CPU inference service for high-resolution DJI aerial rice captures: receives multipart uploads + edge detections, runs 3-stage neural verification & pixel severity scoring, stores media/masks/hard-negatives in Supabase Storage (`inference-media`), serves GeoJSON flight reports, technician reviews, 30-day mission archive sync, and Hard-Negative ZIP exports.
- **Render Hosting Constraints ($25/mo Standard Plan):**
  - `Dockerfile` runs `python manage.py migrate --noinput && python manage.py collectstatic --noinput && gunicorn config.wsgi:application --bind 0.0.0.0:${PORT:-8000} --workers 1 --threads 4 --timeout 120` **[Verified]**.
  - Runs `CELERY_ALWAYS_EAGER=True` in-process (no separate Redis/Celery worker on Render) **[Verified in `render.yaml`/transcripts]**.
  - **2 GB RAM limit:** `torch.set_num_threads(1)` and mini-batching (`GRID_RESNET_BATCH_SIZE=16`) + `np.uint8` canvas keep RAM safely under 2 GB; Render has IPv4-only egress so `DATABASE_URL` MUST use Supabase **Connection Pooler** (`pooler.supabase.com`), not Direct (`db.*.supabase.co`) **[Conversation]**.

---

## 3. Technical Architecture (Current as of 2026-11-30)

1. **Stage 1 — Direct Grid Tiler (`inference/grid_tiler.py`):**
   - Slices incoming frames into edge-snapped `512×512` tiles (`4000×3000` → `48` tiles) with `GRID_TILE_SIZE=512`, `GRID_OVERLAP_RATIO=0.0` **[Verified]**.
2. **Stage 2 — Mini-Batched 4-Class ResNet-50 (`inference/pipeline.py` + `inference/models/resnet.py`):**
   - Runs `inference/weights/resnet50_disease.pth` (`47.2 MB` FP16, 4 classes: `BLB`, `Healthy_Canopy`, `Dead_Lower_Leaves`, `Glare_Water_Soil`) in batches of `16` **[Verified]**.
   - Tiles with `BLB` ≥ `GRID_BLB_CONF_THRESHOLD` (`0.50`) become confirmed detections emitting `[x1, y1, x2, y2]` under `yolo_detections` & `normalized_boxes` **[Verified]**.
   - `Dead_Lower_Leaves`, `Glare_Water_Soil`, borderline `BLB`, and uncertain `Healthy_Canopy` (`blb_prob >= 0.15`) tiles populate `rejected_crops` for top-5 `HardNegativeSample` persistence (`inference/tasks.py`) **[Verified]**.
3. **Stage 3 — 3-Class ResNet-34 U-Net (`inference/models/unet.py`):**
   - Runs `inference/weights/unet_canopy.pth` (`49.0 MB` FP16, `384×384`, classes `Background`, `Healthy_Green_Leaf`, `BLB_Lesion`) **only** on confirmed `BLB` tiles (capped at `GRID_MAX_UNET_TILES=20`; `0` calls if none confirmed), merging onto a `np.uint8` `(H, W)` canvas for `BLB_pixels / (Healthy_Leaf_pixels + BLB_pixels) * 100` **[Verified]**.

---

## 4. Current Status & Recent Changes

- **Complete & Tested Locally (Uncommitted in `cloud-backend/`):**
  - Removed Cloud YOLOv8 (`yolo_tflite.py`, `sahi_slicer.py`, `yolov8n_rice.tflite`, `ai-edge-litert>=2.0.0`) **[Verified]**.
  - Implemented `inference/grid_tiler.py`, refactored `inference/pipeline.py`, updated `inference/tasks.py` (`model_used='grid_resnet50_4class'`), `core/views.py`, `core/tests.py`, `inference/tests.py`, and added self-contained `inference/test_fixtures/` (`demo_blight.jpg`, `demo_healthy.jpg`, `demo_whitehead.jpg`) **[Verified]**.
  - Ran `py_compile`, `makemigrations --check --dry-run` (`No changes detected`), and `python manage.py test --noinput` (`Ran 23 tests in 36.433s — OK`) **[Verified]**.
- **Pending:**
  - Review, commit, and push uncommitted changes to `origin/master` (`leifvash/HumayDrone-Backend.git`) so Render deploys the Grid Tiler pipeline.
  - Note: `cloud-backend/media/` currently has local test-run files (`untracked` in git status because `.gitignore` only ignores `media/captures/` and `media/masks/`, not `media/hard_negatives/` **[Verified]**). Do not commit `media/`.

---

## 5. File & Folder Map (`cloud-backend`)

| Path | Purpose | Antigravity History | State | Claude May Edit? |
|---|---|---|---|---|
| `CLAUDE.md`, `docs/CLAUDE_HANDOFF.md`, `docs/ANTIGRAVITY_CHAT_HISTORY.md` | Handoff & instructions | Created 2026-11-30 | Current | Yes |
| `Dockerfile`, `Procfile`, `requirements.txt`, `runtime.txt` | Render container & deps (`ai-edge-litert` removed 2026-11-30) | Edited | Modified (uncommitted) | Yes |
| `README.md` | Original architecture overview | Pre-existing | **Outdated** (still describes YOLOv8 + 4-class Dead Heart) | Update if needed |
| `config/{settings,urls,celery,wsgi,asgi}.py` | Django + DRF + Celery + Supabase Storage config | Edited earlier | Clean | Yes |
| `core/models.py`, `core/migrations/0001..0006*.py` | `SurveyMission`, `DroneFlight`, `ImageCapture`, `EdgeInferenceResult`, `CloudInferenceResult`, `HardNegativeSample`, `AnalyticsReport` | Created/edited through `0006` | Clean (no pending migrations) | Add new migrations cleanly |
| `core/{views,serializers,urls,auth,storage,archive,admin}.py` | REST endpoints, Supabase JWT auth, `sb_secret_` Storage, 30-day archive, ZIP export | Edited (`views.py` updated 2026-11-30) | `views.py` modified | Yes |
| `inference/grid_tiler.py` | Stage-1 512×512 Direct Grid Tiler & env config | Created 2026-11-30 | Untracked (new) | Yes |
| `inference/pipeline.py` | 3-stage Grid → ResNet-50 → U-Net orchestrator | Refactored 2026-11-30 | Modified | Yes |
| `inference/tasks.py` | Celery eager/async task + top-5 hard-negative saving | Updated 2026-11-30 | Modified | Yes |
| `inference/models/{resnet,unet,__init__}.py` | `RiceDiscolorationResNet50` & `PretrainedResNet34UNet` + FP16 loaders | Edited Nov 28–30 | `__init__.py` modified | Yes |
| `inference/weights/{resnet50_disease,unet_canopy}.pth` | Colab-trained Nov 29 FP16 checkpoints (~46 MB + ~48 MB) | Placed by user Nov 29 | Committed in `6b088f4` | Binary weights |
| `inference/test_fixtures/` | `demo_blight.jpg`, `demo_healthy.jpg`, `demo_whitehead.jpg` | Added 2026-11-30 | Untracked (new) | Yes |
| `core/tests.py`, `inference/tests.py` | 23 unit + integration tests | Updated 2026-11-30 | Modified | Yes |
| `db.sqlite3`, `media/` | Local SQLite DB & local media captures/masks/hard_negatives | Local runtime | Gitignored (`db.sqlite3`, `media/captures/`, `media/masks/`) | **Never commit** |

---

## 6. Environment Variables, Commands & Known Risks

- **Required / Supported Env Vars (names only — never store values):**
  - Core: `SECRET_KEY`, `DEBUG`, `ALLOWED_HOSTS`, `DATABASE_URL` (or `DB_ENGINE`/`DB_NAME`), `CELERY_ALWAYS_EAGER`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND`
  - Supabase: `SUPABASE_URL`, `SUPABASE_SECRET_KEY` (or `SUPABASE_SERVICE_ROLE_KEY`), `SUPABASE_PUBLISHABLE_KEY` (or `SUPABASE_ANON_KEY`), `SUPABASE_STORAGE_BUCKET` (`inference-media`), `SUPABASE_JWT_SECRET`
  - Optional Grid Tiler tuning: `GRID_TILE_SIZE` (`512`), `GRID_OVERLAP_RATIO` (`0.0`), `GRID_BLB_CONF_THRESHOLD` (`0.50`), `GRID_RESNET_BATCH_SIZE` (`16`), `GRID_MAX_UNET_TILES` (`20`)
- **Verified Local Commands (run 2026-11-30 in `cloud-backend/`):**
  - `python -m py_compile inference/grid_tiler.py inference/pipeline.py inference/tasks.py inference/models/__init__.py inference/tests.py core/views.py core/tests.py` → exit `0` **[Verified]**
  - `python manage.py makemigrations --check --dry-run` → `No changes detected` **[Verified]**
  - `python manage.py test --noinput` → `Ran 23 tests in 36.433s — OK` **[Verified]**
- **Known Risks & Next Steps:**
  1. **Uncommitted Refactor:** Commit & push `cloud-backend` (excluding `media/`) to `origin/master` when ready to deploy to Render.
  2. **`.gitignore` gap:** Add `media/hard_negatives/` (or `media/`) to `cloud-backend/.gitignore` so test runs don't leave `?? media/` untracked **[Verified]**.
  3. **`README.md` Drift:** `cloud-backend/README.md` still documents the old YOLOv8 + 4-class Dead Heart architecture **[Verified]**.
