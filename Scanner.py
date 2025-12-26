import cv2 as cv
import numpy as np

# =====================================
# 1️⃣ Load Image
# =====================================
IMAGE_PATH = r"D:\Projects\DL\CV\CV-Document-scanner\image.png"


image = cv.imread(IMAGE_PATH)
if image is None:
    raise FileNotFoundError("❌ Image not found. Check the path!")

orig = image.copy()     # Original image for warping
draw = image.copy()     # For visualization


# =====================================
# 2️⃣ Preprocessing
# =====================================
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
blur = cv.GaussianBlur(gray, (3, 3), 0)
edges = cv.Canny(blur, 75, 200)

# cv.imshow("Edges", edges)


# =====================================
# 3️⃣ Find Document Contour
# =====================================
contours, _ = cv.findContours(
    edges,
    cv.RETR_EXTERNAL,
    cv.CHAIN_APPROX_NONE
)

# Sort contours by area (largest first)
contours = sorted(contours, key=cv.contourArea, reverse=True)

doc_cnt = None

for cnt in contours:
    peri = cv.arcLength(cnt, True)
    approx = cv.approxPolyDP(cnt, 0.02 * peri, True)

    if len(approx) == 4:   # Document has 4 corners
        doc_cnt = approx
        break

if doc_cnt is None:
    raise ValueError("❌ No document contour detected!")

cv.drawContours(draw, [doc_cnt], -1, (0, 255, 0), 2)
# cv.imshow("Document Contour", draw)


# =====================================
# 4️⃣ Order Corner Points
# =====================================
def order_points(pts):
    """
    Orders points as:
    top-left, top-right, bottom-right, bottom-left
    """
    pts = pts.reshape(4, 2)

    # Sort by Y (top to bottom)
    y_sorted = pts[np.argsort(pts[:, 1])]

    top = y_sorted[:2]
    bottom = y_sorted[2:]

    # Sort left to right
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bottom[np.argsort(bottom[:, 0])]

    return np.array([tl, tr, br, bl], dtype="float32")


# =====================================
# 5️⃣ Perspective Warp
# =====================================
def warp_document(image, contour):
    rect = order_points(contour)
    tl, tr, br, bl = rect

    # Compute width
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    # Compute height
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    # Destination points
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]
    ], dtype="float32")

    # Perspective transform
    M = cv.getPerspectiveTransform(rect, dst)
    warped = cv.warpPerspective(image, M, (maxWidth, maxHeight))

    return warped


# =====================================
# 6️⃣ Apply Warp
# =====================================
warped = warp_document(orig, doc_cnt)


# =====================================
# 7️⃣ Threshold (Scanner Effect)
# =====================================
warped_gray = cv.cvtColor(warped, cv.COLOR_BGR2GRAY)

_, scanned = cv.threshold(
    warped_gray,
    160,
    255,
    cv.THRESH_BINARY
)

cv.imshow("Scanned Document", scanned)
cv.waitKey(0)
cv.destroyAllWindows()

