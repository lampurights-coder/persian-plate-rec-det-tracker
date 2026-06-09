#!/usr/bin/env bash

# MinIO standalone manager script (podman/docker)
# License: GNU AGPLv3
# Version: 2025-08-26

CONTAINER_NAME="minio-standalone-2"
IMAGE_NAME="docker.arvancloud.ir/minio/minio"
DATA_DIR="$(pwd)/minio-data"
CONSOLE_PORT=9001
API_PORT=9000

# Default credentials (please change in production)
MINIO_ROOT_USER=${MINIO_ROOT_USER:-"minioadmin"}
MINIO_ROOT_PASSWORD=${MINIO_ROOT_PASSWORD:-"minioadmin"}

run_minio() {
    mkdir -p "$DATA_DIR"

    podman run -d \
        --name $CONTAINER_NAME \
        -p ${API_PORT}:9000 \
        -p ${CONSOLE_PORT}:9001 \
        -e MINIO_ROOT_USER=$MINIO_ROOT_USER \
        -e MINIO_ROOT_PASSWORD=$MINIO_ROOT_PASSWORD \
        -v $DATA_DIR:/data \
        $IMAGE_NAME \
        server /data --console-address ":${CONSOLE_PORT}" 1> /dev/null
}

wait_for_minio() {
    echo "Waiting for MinIO to start..."
    while true
    do
        res=$(podman ps | grep $CONTAINER_NAME | grep -c Up)
        if [ "$res" -eq 1 ]; then
            echo "MinIO started successfully."
            echo "API:    http://127.0.0.1:${API_PORT}"
            echo "WebUI:  http://127.0.0.1:${CONSOLE_PORT}"
            echo "User:   $MINIO_ROOT_USER"
            break
        fi
        sleep 1
    done
}

start() {
    res=$(podman ps | grep $CONTAINER_NAME | grep -c Up)
    if [ "$res" -eq 1 ]; then
        echo "MinIO is already running."
        exit 0
    fi

    res=$(podman ps -a | grep -c $CONTAINER_NAME)
    if [ "$res" -eq 1 ]; then
        podman start $CONTAINER_NAME 1> /dev/null
    else
        run_minio
    fi

    if [ $? -ne 0 ]; then
        echo "Start failed."
        exit 1
    fi
    wait_for_minio
}

stop() {
    podman stop $CONTAINER_NAME 1> /dev/null
    if [ $? -ne 0 ]; then
        echo "Stop failed."
        exit 1
    fi
    echo "MinIO stopped successfully."
}

delete_container() {
    res=$(podman ps | grep -c $CONTAINER_NAME)
    if [ "$res" -eq 1 ]; then
        echo "Please stop MinIO before deleting."
        exit 1
    fi
    podman rm $CONTAINER_NAME 1> /dev/null
    if [ $? -ne 0 ]; then
        echo "Delete container failed."
        exit 1
    fi
    echo "Deleted MinIO container."
}

delete() {
    delete_container
    rm -rf "$DATA_DIR"
    echo "Deleted all MinIO data and container."
}

upgrade() {
    read -p "Upgrade to latest MinIO? (y/n) > " check
    if [[ "$check" == "y" || "$check" == "Y" ]]; then
        stop
        delete_container
        podman pull quay.io/minio/minio:latest
        run_minio
        echo "Upgrade complete."
    else
        echo "Upgrade canceled."
    fi
}

case $1 in
    restart)
        stop
        start
        ;;
    start)
        start
        ;;
    stop)
        stop
        ;;
    delete)
        delete
        ;;
    upgrade)
        upgrade
        ;;
    *)
        echo "Usage: bash minio_embed.sh restart|start|stop|delete|upgrade"
        ;;
esac



###################### usage ######################
# bash minio_embed.sh start     # start MinIO
# bash minio_embed.sh stop      # stop it
# bash minio_embed.sh restart   # restart
# bash minio_embed.sh delete    # delete container + data
# bash minio_embed.sh upgrade   # pull latest MinIO & restart
