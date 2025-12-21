import numpy as np
import cv2

def center_and_resize(gray, out_size=28):
    gray = gray.astype(np.uint8)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    ys, xs = np.where(bw > 0)
    if len(xs) == 0:
        return np.zeros((out_size, out_size), dtype=np.uint8)

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    crop = bw[y0:y1+1, x0:x1+1]

    h, w = crop.shape
    m = max(h, w)
    pad_y = (m - h) // 2
    pad_x = (m - w) // 2
    crop_sq = cv2.copyMakeBorder(crop, pad_y, m-h-pad_y, pad_x, m-w-pad_x, cv2.BORDER_CONSTANT, value=0)

    return cv2.resize(crop_sq, (out_size, out_size), interpolation=cv2.INTER_AREA)

def normalize_for_cnn(img28):
    x = img28.astype(np.float32) / 255.0
    return x.reshape(1, 28, 28, 1)

def fix_emnist_orientation(img28):
    # common EMNIST fix
    img = np.rot90(img28, k=-1)
    img = np.fliplr(img)
    return img
