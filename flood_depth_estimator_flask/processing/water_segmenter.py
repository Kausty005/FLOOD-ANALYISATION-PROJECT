import cv2
import numpy as np

def water_mask_by_color_and_motion(frame, prev_frame=None):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower = np.array([80, 10, 30])
    upper = np.array([160, 255, 255])
    mask_color = cv2.inRange(hsv, lower, upper)
    mask = mask_color
    if prev_frame is not None:
        diff = cv2.absdiff(frame, prev_frame)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, motion = cv2.threshold(gray, 20, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(mask_color, motion)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask > 0