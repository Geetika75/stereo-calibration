"""
Only accept pairs where the checkerboard inner corner are detected correctly in the frames.
This script shows corner [0] as a RED dot on both images so you can
visually confirm they point to the same physical corner before accepting.

Controls:
    SPACE  – accept pair
    S      – skip pair
    ESC    – stop review and calibrate with accepted pairs
"""

import cv2 as cv
import numpy as np
import os, glob

# CONFIG

IMG_DIR     = "calib_imgs"
BOARD_COLS  = 9       # inner corners width
BOARD_ROWS  = 6       # inner corners height
SQUARE_SIZE = 0.027  # metres
OUTPUT_FILE = "stereo_calib.npz"

# CORNER DETECTION 

def find_corners(img, board_size):
    gray  = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray  = clahe.apply(gray)
    flags = (cv.CALIB_CB_ADAPTIVE_THRESH +
             cv.CALIB_CB_NORMALIZE_IMAGE +
             cv.CALIB_CB_FAST_CHECK)
    ret, corners = cv.findChessboardCorners(gray, board_size, flags)
    if ret:
        crit    = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 60, 0.0001)
        corners = cv.cornerSubPix(gray, corners, (11,11), (-1,-1), crit)
    return ret, corners

def per_image_rms(objpoints, imgpoints, K, dist, rvecs, tvecs):
    errs = []
    for i in range(len(objpoints)):
        proj, _ = cv.projectPoints(objpoints[i], rvecs[i], tvecs[i], K, dist)
        errs.append(cv.norm(imgpoints[i], proj, cv.NORM_L2) / len(proj))
    return errs

# MAIN

def calibrate():
    board_size = (BOARD_COLS, BOARD_ROWS)
    crit       = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 100, 1e-6)

    objp = np.zeros((BOARD_ROWS * BOARD_COLS, 3), np.float32)
    objp[:,:2] = np.mgrid[0:BOARD_COLS, 0:BOARD_ROWS].T.reshape(-1,2)
    objp *= SQUARE_SIZE

    left_files  = sorted(glob.glob(os.path.join(IMG_DIR, "left_*.png")))
    right_files = sorted(glob.glob(os.path.join(IMG_DIR, "right_*.png")))
    print(f"Found {len(left_files)} left / {len(right_files)} right images")

    objpoints = []
    imgpts_L  = []
    imgpts_R  = []
    img_shape = None
    skipped   = 0

    print("\nReview each pair.")
    print("RED dot = corner[0] origin. It must be at the SAME physical corner in BOTH images.")
    print("SPACE=accept  S=skip  ESC=stop and calibrate now\n")

    for lf, rf in zip(left_files, right_files):
        imgL = cv.imread(lf)
        imgR = cv.imread(rf)
        if imgL is None or imgR is None:
            skipped += 1; continue

        if img_shape is None:
            img_shape = imgL.shape[:2][::-1]

        retL, cL = find_corners(imgL, board_size)
        retR, cR = find_corners(imgR, board_size)

        name = os.path.basename(lf)
        dL   = imgL.copy()
        dR   = imgR.copy()

        if retL:
            cv.drawChessboardCorners(dL, board_size, cL, retL)
            # RED dot = corner[0], BLUE dot = last corner
            o0L = tuple(cL[0,0].astype(int))
            oNL = tuple(cL[-1,0].astype(int))
            cv.circle(dL, o0L, 12, (0,0,255), -1)    # RED = origin
            cv.circle(dL, oNL, 12, (255,0,0), -1)    # BLUE = end
            cv.putText(dL, "START", (o0L[0]+5, o0L[1]-8),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        if retR:
            cv.drawChessboardCorners(dR, board_size, cR, retR)
            o0R = tuple(cR[0,0].astype(int))
            oNR = tuple(cR[-1,0].astype(int))
            cv.circle(dR, o0R, 12, (0,0,255), -1)
            cv.circle(dR, oNR, 12, (255,0,0), -1)
            cv.putText(dR, "START", (o0R[0]+5, o0R[1]-8),
                       cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        both = retL and retR
        col  = (0,255,0) if both else (0,0,255)
        msg  = "RED dot must be at same corner in BOTH — SPACE=accept  S=skip" if both \
               else "Board not found in both — press S"
        cv.putText(dL, msg, (10,28), cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv.putText(dR, msg, (10,28), cv.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv.putText(dL, name, (10,55), cv.FONT_HERSHEY_SIMPLEX, 0.55, (200,200,200), 1)

        combined = np.hstack([cv.resize(dL,(640,360)),
                               cv.resize(dR,(640,360))])
        cv.imshow("Review — RED dot must match same corner in both | SPACE=ok  S=skip", combined)

        stop = False
        while True:
            key = cv.waitKey(30) & 0xFF
            if key == 32:          # SPACE
                if both:
                    objpoints.append(objp)
                    imgpts_L.append(cL)
                    imgpts_R.append(cR)
                    print(f"  ✓ {name}")
                else:
                    print(f"  ✗ {name} (board missing)")
                    skipped += 1
                break
            elif key == ord('s'):
                print(f"  ✗ {name} (skipped)")
                skipped += 1
                break
            elif key == 27:
                stop = True; break
        if stop:
            print(f"\nStopped early. Calibrating with {len(objpoints)} pairs...")
            break

    cv.destroyAllWindows()
    print(f"\nAccepted: {len(objpoints)}   Skipped: {skipped}")

    if len(objpoints) < 6:
        print("Need at least 6 pairs. Recapture images."); return

    # Individual calibration
    print("\n── Individual calibration ──")
    rms0, K0, d0, rv0, tv0 = cv.calibrateCamera(
        objpoints, imgpts_L, img_shape, None, None)
    rms1, K1, d1, rv1, tv1 = cv.calibrateCamera(
        objpoints, imgpts_R, img_shape, None, None)
    print(f"  Left  RMS : {rms0:.4f}")
    print(f"  Right RMS : {rms1:.4f}")

    # Per-image errors
    e0 = per_image_rms(objpoints, imgpts_L, K0, d0, rv0, tv0)
    e1 = per_image_rms(objpoints, imgpts_R, K1, d1, rv1, tv1)
    print("\n  Per-image RMS (L | R) — removing pairs > 0.5:")
    bad = []
    for i,(a,b) in enumerate(zip(e0,e1)):
        flag = " ← REMOVING" if a>0.5 or b>0.5 else ""
        print(f"    {i:02d}: L={a:.3f}  R={b:.3f}{flag}")
        if a>0.5 or b>0.5: bad.append(i)

    if bad:
        print(f"\n  Removing {len(bad)} bad pair(s)...")
        for i in sorted(bad, reverse=True):
            objpoints.pop(i); imgpts_L.pop(i); imgpts_R.pop(i)
        rms0, K0, d0, rv0, tv0 = cv.calibrateCamera(
            objpoints, imgpts_L, img_shape, None, None)
        rms1, K1, d1, rv1, tv1 = cv.calibrateCamera(
            objpoints, imgpts_R, img_shape, None, None)
        print(f"  Left  RMS after cleanup : {rms0:.4f}")
        print(f"  Right RMS after cleanup : {rms1:.4f}")

    # Stereo calibration
    print("\n── Stereo calibration ──")
    rms_s, K0, d0, K1, d1, R, T, E, F = cv.stereoCalibrate(
        objpoints, imgpts_L, imgpts_R,
        K0, d0, K1, d1, img_shape,
        criteria=crit, flags=cv.CALIB_FIX_INTRINSIC)

    print(f"  Stereo RMS : {rms_s:.4f}")
    print(f"  Baseline   : {abs(float(T.flat[0]))*100:.2f} cm")

    if   rms_s > 1.0: print("  ⚠ RMS > 1.0 — corner flip likely in some pairs, skip those and redo")
    elif rms_s > 0.5: print("  ⚠ RMS 0.5–1.0 — acceptable but not ideal")
    else:             print("  ✓ Good calibration")

    # Rectification 
    print("\n── Rectification ──")
    R1, R2, P1, P2, Q, _, _ = cv.stereoRectify(
        K0, d0, K1, d1, img_shape, R, T,
        flags=cv.CALIB_ZERO_DISPARITY, alpha=1)

    B   = abs(float(P2[0,3])) / float(P1[0,0])
    f   = float(P1[0,0])
    print(f"  f_rect    : {f:.1f} px")
    print(f"  Baseline  : {B*100:.2f} cm")
    print(f"  Disp @ 1m : {f*B/1.0:.1f} px")
    print(f"  Disp @ 3m : {f*B/3.0:.1f} px")
    print(f"  Disp @ 5m : {f*B/5.0:.1f} px")

    # Save 
    np.savez(OUTPUT_FILE,
             K0=K0, d0=d0, K1=K1, d1=d1,
             R=R,   T=T,   E=E,   F=F,
             R1=R1, R2=R2, P1=P1, P2=P2, Q=Q,
             img_shape=np.array(list(img_shape)),
             rms=np.array(rms_s))
    print(f"\n✓ Saved → {OUTPUT_FILE}")

    # Rectification visual check
    print("\nShowing rectification check — green lines must align across both images.")
    print("Press any key to close.")
    imgL = cv.imread(left_files[0])
    imgR = cv.imread(right_files[0])
    mLx,mLy = cv.initUndistortRectifyMap(K0,d0,R1,P1,img_shape,cv.CV_32FC1)
    mRx,mRy = cv.initUndistortRectifyMap(K1,d1,R2,P2,img_shape,cv.CV_32FC1)
    rL = cv.remap(imgL, mLx, mLy, cv.INTER_LINEAR)
    rR = cv.remap(imgR, mRx, mRy, cv.INTER_LINEAR)
    chk = np.hstack([rL, rR])
    for y in range(0, chk.shape[0], 40):
        cv.line(chk, (0,y), (chk.shape[1],y), (0,255,0), 1)
    cv.putText(chk, "Lines must align across both images — if not, skip flipped pairs and redo",
               (10,22), cv.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv.imshow("Rectification Check", cv.resize(chk, (1280,360)))
    cv.waitKey(0)
    cv.destroyAllWindows()


if __name__ == "__main__":
    calibrate()