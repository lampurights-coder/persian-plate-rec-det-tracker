import os
from typing import Dict, Any
import time
import yaml
import json
import asyncio
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.openapi.docs import get_swagger_ui_html
import uvicorn
from utilis.websocket_connection_manager import ConnectionManager, dashboard_broadcaster
from src.aysnc_server import LicensePlateServer, UploaderConfig  # Assuming the async server is in src.async_server

manager = ConnectionManager()
# FastAPI Application
app = FastAPI(docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory="swagger-ui-dist"), name="static")
# NEW: Serve the separate dashboard HTML file
app.mount("/dashboard", StaticFiles(directory="dashboard", html=True), name="dashboard_static")

@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui():
    return get_swagger_ui_html(
        openapi_url="/openapi.json",
        title="Vision Services",
        swagger_js_url="/static/swagger-ui-bundle.js",
        swagger_css_url="/static/swagger-ui.css"
    )

# WebSocket endpoint for dashboard clients
@app.websocket("/ws/dashboard")
async def websocket_dashboard(websocket: WebSocket):
    await manager.connect(websocket)
    try:
        while True:
            await websocket.receive_text()  # keep-alive / ignore incoming
    except WebSocketDisconnect:
        manager.disconnect(websocket)
    except Exception:
        manager.disconnect(websocket)

uploader_service = LicensePlateServer()

@app.post("/start")
async def start_uploader(config: UploaderConfig):
    result = await uploader_service.start(config)
    return result

@app.post("/stop")
async def stop_uploader():
    result = await uploader_service.stop()
    return result

@app.get("/get-config")
async def get_current_config():
    return {
        "yaml_config": uploader_service.yaml_config,
        "runtime_config": {
            "upload_interval": uploader_service.upload_interval,
            "download_verify": uploader_service.download_verify,
            "download_dir": uploader_service.download_dir,
        },
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service_running": uploader_service.running,
        "timestamp": time.time(),
    }

@app.get("/fps")
async def processing_fps():
    return uploader_service.get_fps_metrics()

@app.post("/config")
@app.put("/config")
async def upload_or_replace_config(request: Request):
    if uploader_service.running:
        raise HTTPException(status_code=400, detail="Cannot overwrite config while service is running. Stop first.")
    body_bytes = await request.body()
    if not body_bytes:
        raise HTTPException(status_code=400, detail="Empty request body.")
    body_text = body_bytes.decode("utf-8", errors="ignore")
    parsed_config: Dict[str, Any] = {}
    try:
        parsed_config = json.loads(body_text)
    except Exception:
        try:
            parsed_config = yaml.safe_load(body_text) or {}
            if not isinstance(parsed_config, dict):
                raise ValueError("YAML must be a top-level mapping.")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse body as JSON or YAML: {e}")
    if "upload_interval" in parsed_config and "upload_interval" not in parsed_config:  # Fixed typo handling if needed
        parsed_config["upload_interval"] = parsed_config.pop("upload_intervarl", None)
    write_path = uploader_service.config_path
    if "config_path" in parsed_config and parsed_config["config_path"]:
        write_path = str(parsed_config["config_path"]).strip()
    uploader_service.config_path = write_path
    parent_dir = os.path.dirname(write_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    try:
        with open(write_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(parsed_config, f, default_flow_style=False, sort_keys=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to write config file: {e}")
    uploader_service.yaml_config = parsed_config
    return {"status": "ok", "message": f"Config written to {write_path}", "config": parsed_config}

if __name__ == "__main__":
    uvicorn.run(
        "plate_server:app",
        host="0.0.0.0",
        port=8003,
        reload=False,
        log_level="info",
    )