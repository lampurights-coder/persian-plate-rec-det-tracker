import os
from pathlib import Path
from typing import List, Literal, Optional, Union

import yaml
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field


def load_config(config_path: str = "./configs/config.yaml") -> dict:
    """
    Load a YAML configuration file and return its contents as a dictionary.

    Args:
        config_path (str): Path to the YAML config file. Defaults to './configs/config.yaml'.

    Returns:
        dict: Parsed YAML content as a Python dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        yaml.YAMLError: If there's an error parsing the YAML file.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path, "r") as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as e:
            raise e
    return config


router = APIRouter()


class RTSPUrlItem(BaseModel):
    id: int
    url: str
    status: bool


class PartialRTSPUrlItem(BaseModel):
    id: int
    url: Optional[str] = None
    status: Optional[bool] = None


class Config(BaseModel):
    rtsp_urls: List[RTSPUrlItem] = Field(
        ..., description="List of RTSP camera endpoints"
    )
    output_dir: Union[bool, str] = Field(
        ..., description="Directory to save images or False to disable"
    )
    buffer_size: int = Field(..., ge=1, description="Frame buffer size per camera")
    milvus_service: str = Field(..., description="Milvus service endpoint")
    milvus_collection: str = Field(..., description="Milvus collection name")
    recognition_ws: str = Field(..., description="WebSocket URL for recognition")
    dashboard_ws: str = Field(..., description="WebSocket URL for dashboard")
    dashboard_alarm: str = Field(
        ..., description="HTTP endpoint for alarms from dashboard"
    )
    search_service: Optional[str] = Field(
        None, description="Optional search service endpoint"
    )
    max_failures: int = Field(
        ..., ge=0, description="Max consecutive failures before disconnect"
    )
    disconnect_timeout: int = Field(
        ..., ge=0, description="Timeout (seconds) before forcing disconnect"
    )
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        "ERROR", description="Logging level"
    )
    endpoint: str = Field(..., description="MinIO endpoint URL")
    access_key: str = Field(..., description="MinIO access key")
    secret_key: str = Field(..., description="MinIO secret key")
    bucket: str = Field(..., description="MinIO bucket name")


class PartialConfig(BaseModel):
    rtsp_urls: Optional[List[PartialRTSPUrlItem]] = None
    output_dir: Optional[Union[bool, str]] = None
    buffer_size: Optional[int] = None
    milvus_service: Optional[str] = None
    milvus_collection: Optional[str] = None
    recognition_ws: Optional[str] = None
    dashboard_ws: Optional[str] = None
    dashboard_alarm: Optional[str] = None
    search_service: Optional[str] = None
    max_failures: Optional[int] = None
    disconnect_timeout: Optional[int] = None
    log_level: Optional[Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]] = None
    endpoint: Optional[str] = None
    access_key: Optional[str] = None
    secret_key: Optional[str] = None
    bucket: Optional[str] = None


CONFIG_PATH = "./configs/config.yaml"


def _load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f) or {}


@router.post("", status_code=201)
async def write_config(cfg: Config, request: Request):
    # Prevent modification when services running
    detector = request.app.state.detector_runner
    recognition = request.app.state.recognition_server
    if (detector and detector.is_running()) or (
        recognition and recognition.is_running()
    ):
        raise HTTPException(
            status_code=400,
            detail="Cannot modify config while detector or recognition is running",
        )

    data = cfg.model_dump()
    out = data.get("output_dir")
    if isinstance(out, str) and out:
        os.makedirs(out, exist_ok=True)

    try:
        with open(CONFIG_PATH, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error writing config: {e}")

    return {"detail": f"{CONFIG_PATH} written successfully"}


@router.put("", status_code=200)
async def update_config(cfg: PartialConfig, request: Request):
    """
    Partially update config.yaml. Prevent update if detector or recognition is running.
    Deep-merges RTSP entries by id.
    """

    # Prevent modification while services are running
    detector = request.app.state.detector_runner
    recognition = request.app.state.recognition_server
    if (detector and detector.is_running()) or (
        recognition and recognition.is_running()
    ):
        raise HTTPException(
            status_code=400,
            detail="Cannot modify config while detector or recognition is running",
        )

    try:
        existing = _load_config()
    except FileNotFoundError:
        existing = {}

    updates = cfg.model_dump(exclude_none=True)  # allow False/null updates

    # 1. Merge top-level (except rtsp_urls)
    merged = {**existing}
    for key, val in updates.items():
        if key != "rtsp_urls":
            merged[key] = val

    # 2. Deep-merge RTSP streams
    if "rtsp_urls" in updates:
        existing_map = {cam["id"]: cam.copy() for cam in existing.get("rtsp_urls", [])}
        for upd in updates["rtsp_urls"]:
            existing_map[upd["id"]] = {**existing_map.get(upd["id"], {}), **upd}
        merged["rtsp_urls"] = list(existing_map.values())

    # 3. Manage output_dir creation/removal
    if "output_dir" in updates:
        out = merged.get("output_dir")
        if isinstance(out, str) and out:
            os.makedirs(out, exist_ok=True)

    # 4. Atomic write with backup
    temp_path = CONFIG_PATH + ".tmp"
    with open(temp_path, "w") as f:
        yaml.safe_dump(merged, f, sort_keys=False)
    os.replace(temp_path, CONFIG_PATH)

    return {"detail": f"{CONFIG_PATH} updated successfully"}


if __name__ == "__main__":
    config = load_config()
    print(type(config["milvus_service"]))
    print(type(config))


"""
curl -X POST http://localhost:9009/config \
-H "Content-Type: application/json" \
-d '{
  "rtsp_urls": [
    { "id": 11, "url": "rtsp://admin:Aa123456!@192.168.7.108:554/cam/realmonitor?channel=1&subtype=0", "status": true },
    { "id": 12, "url": "rtsp://admin:admin@192.168.7.45:554/stream1", "status": false },
    { "id": 13, "url": "rtsp://admin:admin@192.168.7.78:554/stream1", "status": false },
    { "id": 14, "url": "rtsp://admin:admin@192.168.7.44:554/stream1", "status": false }
  ],
  "output_dir": false,
  "buffer_size": 10,
  "milvus_service": "http://0.0.0.0:19530/",
  "milvus_collection": "main",
  "recognition_ws": "ws://0.0.0.0:9100",
  "dashboard_ws": "ws://0.0.0.0:8075",
  "max_failures": 5,
  "disconnect_timeout": 5,
  "log_level": "INFO",
  "search_service": "None",
  "dashboard_alarm": "http://192.168.7.41:5000/report",
  "endpoint": "0.0.0.0:9000",
  "access_key": "minioadmin",
  "secret_key": "minioadmin",
  "bucket": "detector-frames"
}'


"""

"""
curl -X PUT http://localhost:9009/config      -H "Content-Type: application/json"      -d '{
       "rtsp_urls": [
         { "id": 12, "status": true }
       ],
       "buffer_size": 20
     }'

"""
