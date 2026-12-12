import cv2
import numpy as np


def leaf_mask(img_bgr, min_area_ratio=0.05):
    """Mask biner (0/255) area daun lewat HSV + thresholding + morfologi.
    Mengembalikan None jika daun tidak terdeteksi dengan jelas."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # rentang hijau-kuning (daun sehat) dan cokelat (area bercak/penyakit)
    m_green = cv2.inRange(hsv, (15, 40, 30), (95, 255, 255))
    m_brown = cv2.inRange(hsv, (0, 40, 20), (15, 255, 200))
    mask = cv2.bitwise_or(m_green, m_brown)
    # operasi morfologi untuk merapikan mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    # ambil kontur terbesar dan isi penuh agar bercak di dalam daun tetap terjaga
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area_ratio * img_bgr.shape[0] * img_bgr.shape[1]:
        return None
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, [c], -1, 255, thickness=cv2.FILLED)
    return filled


def segment_leaf(img_bgr, min_area_ratio=0.05):
    """Hapus background daun. Input/output citra BGR uint8.
    Jika segmentasi gagal, citra asli dikembalikan."""
    m = leaf_mask(img_bgr, min_area_ratio)
    if m is None:
        return img_bgr
    return cv2.bitwise_and(img_bgr, img_bgr, mask=m)
