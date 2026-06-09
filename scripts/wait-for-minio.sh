#!/usr/bin/env bash
set -e

# ────────────────────────────────────────────────
# Configuration (can be overridden via env vars)
# ────────────────────────────────────────────────
: "${MINIO_HOST:=minio}"
: "${MINIO_PORT:=9000}"
: "${WAIT_TIMEOUT:=60}"          # seconds
: "${CONFIG_PATH:=/app/configs/config.yaml}"
: "${DEFAULT_CONFIG:=/default_config.yaml}"

echo "Waiting for MinIO at ${MINIO_HOST}:${MINIO_PORT} (timeout ${WAIT_TIMEOUT}s)..."

# ────────────────────────────────────────────────
# Wait for MinIO (TCP port check)
# ────────────────────────────────────────────────
python3 - <<'PY'
import socket, time, os, sys

host    = os.environ.get("MINIO_HOST", "minio")
port    = int(os.environ.get("MINIO_PORT", "9000"))
timeout = int(os.environ.get("WAIT_TIMEOUT", "60"))

start = time.time()
while True:
    try:
        s = socket.create_connection((host, port), timeout=2)
        s.close()
        print(f"MinIO is reachable at {host}:{port}")
        sys.exit(0)
    except Exception:
        if time.time() - start > timeout:
            print(f"Timed out waiting for MinIO after {timeout}s", file=sys.stderr)
            sys.exit(1)
        time.sleep(1)
PY

# ────────────────────────────────────────────────
# Config initialization logic (like your initContainer)
# ────────────────────────────────────────────────
echo "Checking for application configuration..."

if [ ! -f "$CONFIG_PATH" ]; then
    echo "→ No config.yaml found at ${CONFIG_PATH}"
    echo "→ Copying default config from ${DEFAULT_CONFIG} ..."

    # Make sure parent directory exists (should already, but safe)
    mkdir -p "$(dirname "$CONFIG_PATH")"

    # Copy and set reasonable permissions
    cp "$DEFAULT_CONFIG" "$CONFIG_PATH"
    chmod 644 "$CONFIG_PATH" 2>/dev/null || true

    echo "→ Default config copied successfully."
else
    echo "→ Found existing config at ${CONFIG_PATH} — using it."
fi

# ────────────────────────────────────────────────
# Run the actual application
# ────────────────────────────────────────────────
echo "Starting application..."
exec "$@"