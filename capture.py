import cv2
import numpy as np
import os
import time

# ── CONFIG ───────────────────────────────────────────────
LEFT_CAM_ID  = 1       # change if needed
RIGHT_CAM_ID = 2        # change if needed
CAPTURE_W    = 1280
CAPTURE_H    = 720
FPS          = 30
SAVE_DIR     = "images"
DISP_W, DISP_H = 800, 450
# ─────────────────────────────────────────────────────────

os.makedirs(f"{SAVE_DIR}/left",  exist_ok=True)
os.makedirs(f"{SAVE_DIR}/right", exist_ok=True)


def setup_camera(cam_id):
    cap = cv2.VideoCapture(cam_id, cv2.CAP_DSHOW)   # CAP_DSHOW fixes Windows index issue
    cap.set(cv2.CAP_PROP_FOURCC,       cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
    cap.set(cv2.CAP_PROP_FPS,          FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
    return cap


def sync_grab(capL, capR):
    """Grab both frames at nearly the same time, then retrieve."""
    capL.grab()
    capR.grab()
    retL, fL = capL.retrieve()
    retR, fR = capR.retrieve()
    return retL, fL, retR, fR


def flush(capL, capR, n=20):
    """Flush stale buffered frames."""
    for _ in range(n):
        capL.grab()
        capR.grab()

def center_crop(frame, crop_w, crop_h):
    h, w = frame.shape[:2]
    start_x = (w - crop_w) // 2
    start_y = (h - crop_h) // 2
    return frame[start_y:start_y+crop_h, start_x:start_x+crop_w]

def main():
    print("Opening cameras with DSHOW backend...")
    capL = setup_camera(LEFT_CAM_ID)
    capR = setup_camera(RIGHT_CAM_ID)

    print("LEFT actual:",
      capL.get(cv2.CAP_PROP_FRAME_WIDTH),
      capL.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("RIGHT actual:",
      capR.get(cv2.CAP_PROP_FRAME_WIDTH),
      capR.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not capL.isOpened():
        print(f"ERROR: Could not open LEFT camera at index {LEFT_CAM_ID}")
        print("Try changing LEFT_CAM_ID to 0, 1, 2, or 3 at the top of this file.")
        return
    if not capR.isOpened():
        print(f"ERROR: Could not open RIGHT camera at index {RIGHT_CAM_ID}")
        print("Try changing RIGHT_CAM_ID to 0, 1, 2, or 3 at the top of this file.")
        return

    print("Warming up cameras (2s)...")
    flush(capL, capR, n=60)
    time.sleep(0.5)

    # Confirm actual resolution
    retL, fL, retR, fR = sync_grab(capL, capR)
    if retL and retR:
        print(f"  LEFT  camera: {fL.shape[1]}x{fL.shape[0]}")
        print(f"  RIGHT camera: {fR.shape[1]}x{fR.shape[0]}")
    else:
        print("ERROR: Cameras opened but could not read frames.")
        capL.release(); capR.release()
        return

    print("\nPress  SPACE or S  to save a pair")
    print("Press  Q           to quit\n")

    WIN = "Stereo Capture  |  SPACE=save   Q=quit"
    count = 0

    while True:
        retL, frameL, retR, frameR = sync_grab(capL, capR)

        if not retL or not retR:
            print("Frame read failed — retrying...")
            time.sleep(0.1)
            continue
        
        # Crop both to same region
        CROP_W, CROP_H = 900, 600   # tweak this

        frameL = center_crop(frameL, CROP_W, CROP_H)
        frameR = center_crop(frameR, CROP_W, CROP_H)
        # Resize for display only
        dispL = cv2.resize(frameL, (DISP_W, DISP_H))
        dispR = cv2.resize(frameR, (DISP_W, DISP_H))

        # Label each side
        cv2.putText(dispL, f"LEFT  — saved: {count}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        cv2.putText(dispR, "RIGHT", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        combined = np.hstack([dispL, dispR])
        cv2.imshow(WIN, combined)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Quitting.")
            break

        elif key in (ord('s'), ord(' '), 13):   # S, Space, or Enter
            # Flush buffer then grab a fresh clean frame
            flush(capL, capR, n=3)
            retL, frameL, retR, frameR = sync_grab(capL, capR)

            if retL and retR:
                path_l = f"{SAVE_DIR}/left/img_{count:02d}.png"
                path_r = f"{SAVE_DIR}/right/img_{count:02d}.png"
                cv2.imwrite(path_l, frameL)
                cv2.imwrite(path_r, frameR)
                count += 1
                print(f"  ✅ Saved pair {count:02d}  →  {path_l}  |  {path_r}")

                # Green flash confirmation
                flash = np.full_like(combined, (0, 200, 0))
                cv2.imshow(WIN, cv2.addWeighted(combined, 0.5, flash, 0.5, 0))
                cv2.waitKey(300)
            else:
                print("  ❌ Frame read failed on save attempt")

    capL.release()
    capR.release()
    cv2.destroyAllWindows()
    print(f"\nDone — {count} pairs saved to '{SAVE_DIR}/left' and '{SAVE_DIR}/right'")
    print("Next step: python calibrate.py")


if __name__ == "__main__":
    main()