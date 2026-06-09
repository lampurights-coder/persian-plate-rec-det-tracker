# Plate tracker — Docker (headless live view)

The tracker runs **without a display**. Every frame it overwrites a single
`latest.jpg` file in the mounted output directory.  
Open that file on your **host** with any auto-refresh viewer and you get a live
preview — no X11 forwarding, no VNC needed.

---

## How the live view works

```
Container (GPU)                      Host
────────────────────────────────     ──────────────────────────────────
/output/latest.jpg  ◄──────────────► /home/mohmd/Downloads/plate_output/latest.jpg
        │ overwritten every frame
        └── atomic write (tmp → rename), viewer never sees a torn frame
```

### Viewers that auto-refresh a JPEG file

| Tool | Command on host |
|------|----------------|
| **feh** (fastest, no GUI overhead) | `feh --reload 0.5 /home/mohmd/Downloads/plate_output/latest.jpg` |
| **eog** (GNOME image viewer) | `eog /home/mohmd/Downloads/plate_output/latest.jpg` then press `Ctrl+R` toggle for auto-reload |
| **Shotwell** | Open file, it polls automatically |
| **VLC** | `vlc --demux=image --image-duration=-1 /home/mohmd/Downloads/plate_output/latest.jpg` |
| **watch + ffmpeg** (terminal) | `watch -n 0.5 "cp /home/mohmd/Downloads/plate_output/latest.jpg /tmp/l.jpg"` then open `/tmp/l.jpg` |

Install feh if missing:
```bash
sudo apt install feh
```

---

## Step 1 — Create Docker network

```bash
sudo docker network create plate-app-net
```

---

## Step 2 — Run MinIO

```bash
sudo docker run -d \
  --name minio \
  --network plate-app-net \
  -p 9000:9000 \
  -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin \
  -e MINIO_ROOT_PASSWORD=minioadmin \
  -v minio-plate-data:/data \
  docker.arvancloud.ir/minio/minio:latest \
  server /data --console-address ":9001"
```

---

## Step 3 — Run plate API (`plate_label_minio_writer`)

```bash
sudo docker run \
  --name plate_label_minio_writer \
  --network plate-app-net \
  --gpus all \
  -p 8003:8003 \
  -v /home/mohmd/Downloads/license-plate-develop_qamsari/configs:/app/configs \
  -e MINIO_HOST=minio \
  -e MINIO_PORT=9000 \
  plate_label_minio_writer:latest \
  /usr/local/bin/wait-for-minio.sh python -m plate_server
```

---

## Step 4 — Build tracker image (once)

```bash
cd /home/mohmd/Downloads/plate
sudo docker build -t plate_tracker:latest .
```

---

## Step 5 — Create output folder on host

```bash
mkdir -p /home/mohmd/Downloads/plate_output
```

---

## Step 6 — Run tracker with live-image output

```bash
sudo docker run -d \
  --name plate_tracker \
  --network plate-app-net \
  --gpus all \
  -v /home/mohmd/Downloads/license-plate-develop_qamsari/configs:/app/configs:ro \
  -v /home/mohmd/Downloads/plate/models:/app/models:ro \
  -v /home/mohmd/Downloads/plate/dictionary_plate:/app/dictionary_plate:ro \
  -v /home/mohmd/Downloads/plate_output:/output \
  -e PLATE_OUTPUT_DIR=/output \
  plate_tracker:latest \
  python -m src.tracker \
    --config /app/configs/config.yaml \
    --detector_model   /app/models/best.engine \
    --recognition_model /app/models/rb_scaner_fp16.engine \
    --reid_model        /app/models/osnet_x0_25_msmt17_openvino_model \
    --output_dir /output \
    --fps 15
```

The container writes two files (by default):

| File on host | Description |
|---|---|
| `/home/mohmd/Downloads/plate_output/latest.jpg` | Overwritten every frame — open with feh |
| `/home/mohmd/Downloads/plate_output/plate_tracking_output.mp4` | Full recording (finalized on stop) |

---

## Step 7 — Watch live on host

```bash
feh --reload 0.5 /home/mohmd/Downloads/plate_output/latest.jpg
```

`--reload 0.5` re-reads the file every 0.5 seconds.  
Press `q` to quit feh.

---

## Useful commands

```bash
# Follow container logs (shows OCR results per frame)
sudo docker logs -f plate_tracker

# Stop and remove tracker (mp4 is finalized on stop)
sudo docker stop plate_tracker && sudo docker rm plate_tracker

# Only live JPEG, skip mp4 (faster I/O)
# add --no_video to the python -m src.tracker command above

# Only mp4, skip live JPEG
# add --no_live to the python -m src.tracker command above
```

---

## All-in-one quick reference

```bash
# network
sudo docker network create plate-app-net

# minio
sudo docker run -d --name minio --network plate-app-net \
  -p 9000:9000 -p 9001:9001 \
  -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin \
  -v minio-plate-data:/data \
  docker.arvancloud.ir/minio/minio:latest server /data --console-address ":9001"

# plate API
sudo docker run -d --name plate_label_minio_writer --network plate-app-net \
  --gpus all -p 8003:8003 \
  -v /home/mohmd/Downloads/license-plate-develop_qamsari/configs:/app/configs \
  -e MINIO_HOST=minio -e MINIO_PORT=9000 \
  plate_label_minio_writer:latest \
  /usr/local/bin/wait-for-minio.sh python -m plate_server

# tracker
mkdir -p /home/mohmd/Downloads/plate_output
sudo docker run -d --name plate_tracker --network plate-app-net --gpus all \
  -v /home/mohmd/Downloads/license-plate-develop_qamsari/configs:/app/configs:ro \
  -v /home/mohmd/Downloads/plate/models:/app/models:ro \
  -v /home/mohmd/Downloads/plate/dictionary_plate:/app/dictionary_plate:ro \
  -v /home/mohmd/Downloads/plate_output:/output \
  -e PLATE_OUTPUT_DIR=/output \
  plate_tracker:latest \
  python -m src.tracker \
    --config /app/configs/config.yaml \
    --detector_model    /app/models/best.engine \
    --recognition_model /app/models/rb_scaner_fp16.engine \
    --reid_model        /app/models/osnet_x0_25_msmt17_openvino_model \
    --output_dir /output --fps 15

# live view on host
feh --reload 0.5 /home/mohmd/Downloads/plate_output/latest.jpg
```
