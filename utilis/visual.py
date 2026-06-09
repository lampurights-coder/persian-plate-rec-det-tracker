import cv2
import numpy as np

def resize_frame(frame, target_width=640):
    """
    Resize frame while keeping aspect ratio
    """
    h, w = frame.shape[:2]
    scale = target_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h))


def stack_and_show_frames(
    sync_data,
    stack_mode="vertical",
    window_name="Synchronized Frames",
    target_width=640
):
    """
    Resize, stack synchronized frames, and display them.

    Args:
        sync_data (list): [(frame: np.ndarray, cam_id: int), ...]
        stack_mode (str): "vertical" or "horizontal"
        window_name (str): OpenCV window name
        target_width (int): width to resize each frame to
    """

    if not sync_data:
        return

    resized_frames = []

    for frame, cam_id in sync_data:
        if frame is None:
            continue

        # Resize frame
        frame_resized = resize_frame(frame, target_width)

        # Optional: put camera ID text
        cv2.putText(
            frame_resized,
            f"Cam {cam_id}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        resized_frames.append(frame_resized)

    if len(resized_frames) == 0:
        return

    # Make sure all frames have same height (for hstack)
    if stack_mode == "horizontal":
        min_h = min(f.shape[0] for f in resized_frames)
        resized_frames = [
            cv2.resize(f, (f.shape[1], min_h)) for f in resized_frames
        ]
        stacked = np.hstack(resized_frames)
    else:
        # Make sure all frames have same width (for vstack)
        min_w = min(f.shape[1] for f in resized_frames)
        resized_frames = [
            cv2.resize(f, (min_w, f.shape[0])) for f in resized_frames
        ]
        stacked = np.vstack(resized_frames)

    cv2.imshow(window_name, stacked)
    cv2.waitKey(1)
