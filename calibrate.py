import cv2
import numpy as np
import glob
import os

# --- CONFIG ---
CHECKERBOARD = (9, 6)       # inner corners (cols, rows)
SQUARE_SIZE  = 9.0         # mm — change to your actual size
IMAGE_DIR    = "images"
OUT_DIR      = "calibration_data"
os.makedirs(OUT_DIR, exist_ok=True)

# Prepare 3D object points
objp = np.zeros((CHECKERBOARD[0] * CHECKERBOARD[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE_SIZE

obj_points, img_points_l, img_points_r = [], [], []

criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

left_imgs  = sorted(glob.glob(f"{IMAGE_DIR}/left/*.png"))
right_imgs = sorted(glob.glob(f"{IMAGE_DIR}/right/*.png"))

print(f"Found {len(left_imgs)} pairs")

for l_path, r_path in zip(left_imgs, right_imgs):
    img_l = cv2.imread(l_path)
    img_r = cv2.imread(r_path)
    gray_l = cv2.cvtColor(img_l, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2GRAY)

    ret_l, corners_l = cv2.findChessboardCorners(gray_l, CHECKERBOARD, None)
    ret_r, corners_r = cv2.findChessboardCorners(gray_r, CHECKERBOARD, None)

    if ret_l and ret_r:
        corners_l = cv2.cornerSubPix(gray_l, corners_l, (11,11), (-1,-1), criteria)
        corners_r = cv2.cornerSubPix(gray_r, corners_r, (11,11), (-1,-1), criteria)
        obj_points.append(objp)
        img_points_l.append(corners_l)
        img_points_r.append(corners_r)
        print(f"  ✓ {os.path.basename(l_path)}")
    else:
        print(f"  ✗ Skipped {os.path.basename(l_path)} (detection failed)")

img_size = gray_l.shape[::-1]

# Calibrate each camera individually
print("\nCalibrating LEFT camera...")
ret_l, K_l, D_l, _, _ = cv2.calibrateCamera(obj_points, img_points_l, img_size, None, None)
print(f"  Left reprojection error:  {ret_l:.4f} px")

print("Calibrating RIGHT camera...")
ret_r, K_r, D_r, _, _ = cv2.calibrateCamera(obj_points, img_points_r, img_size, None, None)
print(f"  Right reprojection error: {ret_r:.4f} px")

# Stereo calibration
print("\nRunning stereo calibration...")
flags = cv2.CALIB_FIX_INTRINSIC
ret_s, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
    obj_points, img_points_l, img_points_r,
    K_l, D_l, K_r, D_r,
    img_size, flags=flags,
    criteria=criteria
)
print(f"  Stereo reprojection error: {ret_s:.4f} px")

# Stereo rectification
R1, R2, P1, P2, Q, roi_l, roi_r = cv2.stereoRectify(
    K_l, D_l, K_r, D_r, img_size, R, T, alpha=0
)

# Save everything
np.savez(f"{OUT_DIR}/stereo_calib.npz",
    K_l=K_l, D_l=D_l, K_r=K_r, D_r=D_r,
    R=R, T=T, E=E, F=F,
    R1=R1, R2=R2, P1=P1, P2=P2, Q=Q
)
print(f"\n✅ Calibration saved to {OUT_DIR}/stereo_calib.npz")