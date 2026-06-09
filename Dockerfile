FROM nvcr.io/nvidia/tensorrt:24.08-py3

# Prevent Python from writing pyc files & buffering
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install ultralytics
RUN pip install opencv-python-headless 

COPY configs/config.yaml /default_config.yaml  
# application source into the image
COPY . /app
WORKDIR /app

# the wait-for-minio helper into the image
COPY scripts/wait-for-minio.sh /usr/local/bin/wait-for-minio.sh
RUN chmod +x /usr/local/bin/wait-for-minio.sh

EXPOSE 8003

# # By default run the wait script which will wait for MinIO then exec your app command
RUN pip install --trusted-host mirror2.chabokan.net \
    -i https://mirror2.chabokan.net/pypi/simple/ \
    fastapi uvicorn websockets msgpack pytz minio onnxruntime cupy-cuda12x
RUN pip install -i https://package-mirror.liara.ir/repository/pypi/simple boxmot msgpack_numpy python-multipart
ENV YOLO_CONFIG_DIR=/tmp/Ultralytics
CMD ["/usr/local/bin/wait-for-minio.sh", "python", "-m", "plate_server"]