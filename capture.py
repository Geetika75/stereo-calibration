"""
Captures stereo image pairs from two external USB webcams and saves them
to disk. Calibration is handled separately in another script.

Controls during capture:
    SPACE  – save current frame pair (hold board still first!)
    ESC    – quit
"""

import cv2 as cv
import numpy as np
import os
import threading
import time

# CONFIG 

# webcam (if any) is index 0, so external USB webcams typically start at 1.
# Run with --list-cameras if you're not sure which index is which.
LEFT_CAM_INDEX  = 0
RIGHT_CAM_INDEX = 1

FRAME_WIDTH     = 1280
FRAME_HEIGHT    = 720

BOARD_ROWS      = 6          # inner corners rows, not squares
BOARD_COLS      = 9          # inner corners cols, not squares
PAIRS_NEEDED    = 30
SAVE_DIR        = "calib_imgs"


# HELPER: LIST AVAILABLE CAMERAS 

def list_cameras(max_index=10):
    """Quickly probe camera indices to help you identify left/right cams."""
    print("Probing camera indices...")
    for i in range(max_index):
        cap = cv.VideoCapture(i, cv.CAP_DSHOW if os.name == "nt" else cv.CAP_ANY)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                print(f"  Index {i}: OK  (frame shape {frame.shape})")
            else:
                print(f"  Index {i}: opened but no frame")
            cap.release()
        else:
            print(f"  Index {i}: not available")


# CAMERA READER THREAD 

class CameraReader(threading.Thread):
    def __init__(self, index, name="cam", width=FRAME_WIDTH, height=FRAME_HEIGHT):
        super().__init__(daemon=True, name=name)
        self.index  = index
        self.width  = width
        self.height = height
        self._lock  = threading.Lock()
        self._frame = None
        self._ok    = False
        self._stop  = threading.Event()

    def run(self):
        # CAP_DSHOW improves startup reliability on Windows; harmless to
        # fall back to default backend elsewhere.
        backend = cv.CAP_DSHOW if os.name == "nt" else cv.CAP_ANY
        cap = cv.VideoCapture(self.index, backend)
        cap.set(cv.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"[{self.name}] Cannot open camera index {self.index}")
            return
        print(f"[{self.name}] Camera {self.index} opened")

        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.02)
                continue
            with self._lock:
                self._frame = frame
                self._ok    = True
        cap.release()

    def get_frame(self):
        with self._lock:
            return self._ok, (self._frame.copy() if self._frame is not None else None)

    def stop(self):
        self._stop.set()


# STEP 1: CAPTURE PAIRS 

def capture_pairs():
    os.makedirs(SAVE_DIR, exist_ok=True)

    reader0 = CameraReader(LEFT_CAM_INDEX, "cam0-left")
    reader1 = CameraReader(RIGHT_CAM_INDEX, "cam1-right")
    reader0.start()
    reader1.start()

    print("Waiting for cameras to warm up...")
    time.sleep(2.0)

    saved   = 0
    criteria = (cv.TERM_CRITERIA_EPS + cv.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    board_size = (BOARD_COLS, BOARD_ROWS)

    print(f"\nCapturing {PAIRS_NEEDED} pairs.")
    print("Position the checkerboard, hold it STILL, then press SPACE to capture.")
    print("Green overlay = board detected in BOTH cameras. Only save green frames.\n")

    while saved < PAIRS_NEEDED:
        ok0, f0 = reader0.get_frame()
        ok1, f1 = reader1.get_frame()
        if not ok0 or not ok1 or f0 is None or f1 is None:
            time.sleep(0.01)
            continue

        g0 = cv.cvtColor(f0, cv.COLOR_BGR2GRAY)
        g1 = cv.cvtColor(f1, cv.COLOR_BGR2GRAY)
        ret0, corners0 = cv.findChessboardCorners(g0, board_size, None)
        ret1, corners1 = cv.findChessboardCorners(g1, board_size, None)

        disp0 = f0.copy()
        disp1 = f1.copy()

        both_found = ret0 and ret1
        color = (0, 255, 0) if both_found else (0, 0, 255)

        if ret0:
            cv.drawChessboardCorners(disp0, board_size, corners0, ret0)
        if ret1:
            cv.drawChessboardCorners(disp1, board_size, corners1, ret1)

        status = f"[{saved}/{PAIRS_NEEDED}]  {'BOARD DETECTED - press SPACE' if both_found else 'Move board so BOTH cameras see it'}"
        cv.putText(disp0, status, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        cv.putText(disp1, status, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        combined = np.hstack([
            cv.resize(disp0, (640, 360)),
            cv.resize(disp1, (640, 360)),
        ])
        cv.imshow("Stereo Calibration Capture  |  LEFT  --  RIGHT", combined)

        key = cv.waitKey(1) & 0xFF
        if key == 27:
            break
        if key == 32 and both_found:   # SPACE
            # Subpixel refine
            c0 = cv.cornerSubPix(g0, corners0, (11, 11), (-1, -1), criteria)
            c1 = cv.cornerSubPix(g1, corners1, (11, 11), (-1, -1), criteria)

            cv.imwrite(os.path.join(SAVE_DIR, f"left_{saved:03d}.png"),  f0)
            cv.imwrite(os.path.join(SAVE_DIR, f"right_{saved:03d}.png"), f1)
            saved += 1
            print(f"  Saved pair {saved}/{PAIRS_NEEDED}")

    reader0.stop()
    reader1.stop()
    cv.destroyAllWindows()
    print(f"\nCapture done. {saved} pairs saved to '{SAVE_DIR}/'")
    return saved


# MAIN 

if __name__ == "__main__":
    import sys

    if "--list-cameras" in sys.argv:
        list_cameras()
    else:
        capture_pairs()