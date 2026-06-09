# import cv2
# import numpy as np
# from typing import List, Tuple, Optional

# # Type alias: each element is (frame_array, frame_index)
# FramesType = List[Tuple[np.ndarray, int]]

# def stack_images(image_paths, output_path='stacked.jpg', resize_to_first=True):
#     images = [cv2.imread(path) for path in image_paths if cv2.imread(path) is not None]
    
#     print(f"Found {len(images)} valid images")  # Debug line
    
#     if len(images) == 0:
#         print("No valid images found!")
#         return None
    
#     # Check if images loaded properly
#     for i, img in enumerate(images):
#         if img is None:
#             print(f"Failed to load image {i}")
#         else:
#             print(f"Image {i}: {img.shape}")  # Shows HxWxC
    
#     ref_h, ref_w = images[0].shape[:2]
#     print(f"Reference size: {ref_h}x{ref_w}")
    
#     resized_images = [cv2.resize(img, (ref_w, ref_h)) for img in images]
#     stacked = np.hstack(resized_images)
    
#     cv2.imwrite(output_path, stacked)
#     print(f"Saved to: {output_path}")  # Confirm save
    
#     # DISPLAY to see result (remove after testing)
#     # cv2.imshow('Stacked Images', stacked)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
    
#     return stacked

# def stack_frames(frames_list, output_path='stacked_frames.jpg'):
#     """
#     Stack frames from [(frame_array, id), ...] format horizontally.
    
#     Args:
#         frames_list: list of tuples like [(array, 11), (array, 12), ...]
#         output_path: path to save stacked image
#     """
#     if not frames_list:
#         print("No frames provided!")
#         return None
    
#     # Extract just the frame arrays (ignore IDs)
#     frames = [frame[0] for frame in frames_list if len(frame) > 0 and frame[0] is not None]
    
#     # print(f"Processing {len(frames)} frames")
    
#     if len(frames) == 0:
#         print("No valid frames found!")
#         return None
    
#     if len(frames) == 1:
#         cv2.imwrite(output_path, frames[0])
#         return frames[0]
    
#     # All your frames are already (1080, 1920, 3) - same size!
#     # No resize needed, just stack directly
#     stacked = np.hstack(frames)
    
#     # print(f"Stacked shape: {stacked.shape}")  # Should be (1080, 1920*n_frames, 3)
    
#     # Save result
#     cv2.imwrite(output_path, stacked)
    
#     # Optional: Display
#     # cv2.imshow('Stacked Frames', stacked)
#     # cv2.waitKey(0)
#     # cv2.destroyAllWindows()
    
#     return stacked

# # Test with your paths
# # paths = ['/home/arshia/Pictures/h-pplate.png', '/home/arshia/Pictures/plate.jpg', '/home/arshia/Pictures/porche.jpg']
# # result = stack_images(paths)


# def get_frame_as_image(
#     frames: FramesType,
#     idx: int = 0,
#     save_path: Optional[str] = None
# ) -> np.ndarray:
#     """
#     Extract one frame from `frames` and optionally save it to disk.

#     Parameters
#     ----------
#     frames : list of (np.ndarray, int)
#         Your frames container, e.g. [(frame0, 11), (frame1, 12), ...].
#     idx : int
#         Which element of the list to use (0-based).
#     save_path : str or None
#         If not None, the image will be saved to this path using cv2.imwrite.

#     Returns
#     -------
#     img : np.ndarray
#         Image in the same format as cv2.imread (H x W x 3, uint8, BGR).
#     """
#     frame_array, _ = frames[idx]

#     # Make sure it's uint8 for OpenCV
#     if frame_array.dtype != np.uint8:
#         frame_array = frame_array.astype(np.uint8)

#     if save_path is not None:
#         cv2.imwrite(save_path, frame_array)  # saves as image file on disk[web:4][web:8]

#     # This is already a valid OpenCV image
#     return frame_array


# # Example usage:
# # img = get_frame_as_image(frames, idx=0, save_path="frame0.png")
# # cv2.imshow("frame0", img)
# # cv2.waitKey(0)
# # cv2.destroyAllWindows()

import cv2
import numpy as np

# List of image paths
paths = ["/home/arshia/Downloads/projects/plate detector recognation/plates/B/b_1.jpg", "/home/arshia/Downloads/projects/plate detector recognation/plates/JIM/67.jpg", "/home/arshia/Downloads/projects/plate detector recognation/plates/omimi/unnamed.jpg"]

# Read images
imgs = [cv2.imread(p) for p in paths]

# Optionally resize all to the same size (use size of first image)
h, w = imgs[0].shape[:2]
imgs = [cv2.resize(im, (w, h)) for im in imgs]

# Horizontal stack
hstack = np.hstack(imgs)
cv2.imwrite("stack_horizontal2.png", hstack)

# Vertical stack
vstack = np.vstack(imgs)
cv2.imwrite("stack_vertical2.png", vstack)
