import cv2
import numpy as np
import glob
import os

# ── CONFIG ───────────────────────────────────────────────
CALIB_FILE = "calibration_data/stereo_calib.npz"
IMAGE_DIR  = "images"
DISP_W, DISP_H = 900, 500
# ─────────────────────────────────────────────────────────

# Load calibration data
data = np.load(CALIB_FILE)
K_l, D_l = data["K_l"], data["D_l"]
K_r, D_r = data["K_r"], data["D_r"]
R1, R2   = data["R1"],  data["R2"]
P1, P2   = data["P1"],  data["P2"]
Q        = data["Q"]

# Load all image pairs
left_imgs  = sorted(glob.glob(f"{IMAGE_DIR}/left/*.png"))
right_imgs = sorted(glob.glob(f"{IMAGE_DIR}/right/*.png"))

if not left_imgs:
    print("ERROR: No images found in images/left/")
    exit()

print(f"Found {len(left_imgs)} pairs — press SPACE/N to go next, P for previous, Q to quit\n")

idx = 0

while True:
    img_l = cv2.imread(left_imgs[idx])
    img_r = cv2.imread(right_imgs[idx])

    h, w = img_l.shape[:2]

    # Compute rectification maps (do this once per image size)
    map_l1, map_l2 = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, (w, h), cv2.CV_16SC2)
    map_r1, map_r2 = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, (w, h), cv2.CV_16SC2)

    # Apply rectification
    rect_l = cv2.remap(img_l, map_l1, map_l2, cv2.INTER_LINEAR)
    rect_r = cv2.remap(img_r, map_r1, map_r2, cv2.INTER_LINEAR)

    # Resize for display
    disp_l = cv2.resize(rect_l, (DISP_W, DISP_H))
    disp_r = cv2.resize(rect_r, (DISP_W, DISP_H))

    combined = np.hstack([disp_l, disp_r])

    # Draw horizontal epipolar lines every 40 pixels
    for y in range(0, DISP_H, 40):
        cv2.line(combined, (0, y), (DISP_W * 2, y), (0, 255, 0), 1)

    # Draw center crosshair guides
    cv2.line(combined, (0, DISP_H // 2), (DISP_W * 2, DISP_H // 2), (0, 200, 255), 1)

    # Label
    name = os.path.basename(left_imgs[idx])
    cv2.putText(combined, f"Pair {idx+1}/{len(left_imgs)}  —  {name}",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(combined, "LEFT (rectified)",
                (15, DISP_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
    cv2.putText(combined, "RIGHT (rectified)",
                (DISP_W + 15, DISP_H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)
    cv2.putText(combined, "SPACE/N=next  P=prev  Q=quit",
                (DISP_W - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 200, 200), 1)

    cv2.imshow("Rectification Validation  |  Features must align on green lines", combined)

    key = cv2.waitKey(0) & 0xFF

    if key == ord('q'):
        print("Quitting.")
        break
    elif key in (ord('n'), ord(' ')):     # next
        idx = min(idx + 1, len(left_imgs) - 1)
    elif key == ord('p'):                 # previous
        idx = max(idx - 1, 0)

cv2.destroyAllWindows()