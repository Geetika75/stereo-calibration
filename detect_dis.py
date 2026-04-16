import cv2
import numpy as np
import time

# ── CONFIG ───────────────────────────────────────────────
LEFT_CAM_ID   = 1
RIGHT_CAM_ID  = 2
CAPTURE_W     = 1280
CAPTURE_H     = 720
FPS           = 30
CALIB_FILE    = "calibration_data/stereo_calib.npz"

YOLO_WEIGHTS  = "50.pt"
CONF_THRESH   = 0.5

DISP_W, DISP_H = 960, 540

NUM_DISPARITIES = 96
BLOCK_SIZE      = 9
SGBM_P1         = 8  * 3 * BLOCK_SIZE ** 2
SGBM_P2         = 32 * 3 * BLOCK_SIZE ** 2
# ─────────────────────────────────────────────────────────

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠  ultralytics not found. Run:  pip install ultralytics")
    print("   Continuing in disparity-only mode.\n")


def open_camera(cam_id):
    backends = [
        (cv2.CAP_DSHOW, f"DSHOW index {cam_id}"),
        (cv2.CAP_MSMF,  f"MSMF  index {cam_id}"),
        (cv2.CAP_ANY,   f"AUTO  index {cam_id}"),
    ]
    for backend, label in backends:
        cap = cv2.VideoCapture(cam_id, backend)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC,       cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAPTURE_W)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_H)
            cap.set(cv2.CAP_PROP_FPS,          FPS)
            cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
            ok, _ = cap.read()
            if ok:
                print(f"  ✅ Camera {cam_id} opened via {label}")
                return cap
            cap.release()
    return None


def sync_grab(capL, capR):
    capL.grab(); capR.grab()
    retL, fL = capL.retrieve()
    retR, fR = capR.retrieve()
    return retL, fL, retR, fR


def flush(capL, capR, n=20):
    for _ in range(n):
        capL.grab(); capR.grab()


def load_calibration(path):
    data = np.load(path)
    return (data["K_l"], data["D_l"],
            data["K_r"], data["D_r"],
            data["R1"],  data["R2"],
            data["P1"],  data["P2"],
            data["Q"])


def build_rectify_maps(K_l, D_l, K_r, D_r, R1, R2, P1, P2, size):
    mL1, mL2 = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, size, cv2.CV_16SC2)
    mR1, mR2 = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, size, cv2.CV_16SC2)
    return (mL1, mL2), (mR1, mR2)


def build_stereo_matcher():
    return cv2.StereoSGBM_create(
        minDisparity          = 0,
        numDisparities        = NUM_DISPARITIES,
        blockSize             = BLOCK_SIZE,
        P1                    = SGBM_P1,
        P2                    = SGBM_P2,
        disp12MaxDiff         = 1,
        uniquenessRatio       = 10,
        speckleWindowSize     = 100,
        speckleRange          = 32,
        preFilterCap          = 63,
        mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )


def compute_depth_map(grayL, grayR, matcher, Q):
    disparity = matcher.compute(grayL, grayR).astype(np.float32) / 16.0
    points_3d = cv2.reprojectImageTo3D(disparity, Q)
    depth     = points_3d[:, :, 2]
    depth[depth <= 0]     = np.nan
    depth[depth > 15_000] = np.nan
    return depth


def median_depth_in_box(depth_map, x1, y1, x2, y2):
    roi   = depth_map[y1:y2, x1:x2]
    valid = roi[np.isfinite(roi)]
    return float(np.median(valid)) if len(valid) > 10 else float("nan")


COLORS = [
    (0, 255, 0), (255, 100, 0), (0, 100, 255),
    (255, 0, 200), (0, 200, 255), (200, 255, 0),
]

def draw_detections(frame, results, depth_map, scale_x, scale_y):
    if results is None:
        return frame
    for i, box in enumerate(results.boxes):
        conf  = float(box.conf[0])
        cls   = int(box.cls[0])
        label = results.names[cls]

        bx1, by1, bx2, by2 = map(int, box.xyxy[0])

        dx1 = int(bx1 * scale_x); dy1 = int(by1 * scale_y)
        dx2 = int(bx2 * scale_x); dy2 = int(by2 * scale_y)
        H_d, W_d = depth_map.shape
        dx1, dx2 = max(0, dx1), min(W_d - 1, dx2)
        dy1, dy2 = max(0, dy1), min(H_d - 1, dy2)

        dist_mm = median_depth_in_box(depth_map, dx1, dy1, dx2, dy2)
        color   = COLORS[i % len(COLORS)]

        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)

        if np.isfinite(dist_mm):
            text = f"{label} {conf:.0%}  {dist_mm/1000:.2f} m"
        else:
            text = f"{label} {conf:.0%}  --"

        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (bx1, by1 - th - 10), (bx1 + tw + 6, by1), color, -1)
        cv2.putText(frame, text, (bx1 + 3, by1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    return frame


def colorize_disparity(depth_map, out_size):
    d    = np.nan_to_num(depth_map, nan=0, posinf=0, neginf=0)
    d    = np.clip(d, 0, 8000)
    d_u8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.resize(cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO), out_size)


def main():
    print("Loading calibration data…")
    try:
        K_l, D_l, K_r, D_r, R1, R2, P1, P2, Q = load_calibration(CALIB_FILE)
        print("  ✅ Calibration loaded")
    except FileNotFoundError:
        print(f"  ❌ {CALIB_FILE} not found — run calibrate.py first")
        return

    model = None
    if YOLO_AVAILABLE:
        print(f"Loading YOLO ({YOLO_WEIGHTS})…")
        try:
            model = YOLO(YOLO_WEIGHTS)
            print("  ✅ YOLO loaded")
        except Exception as e:
            print(f"  ⚠  YOLO load failed: {e}")

    print(f"\nOpening cameras  LEFT={LEFT_CAM_ID}  RIGHT={RIGHT_CAM_ID}…")
    capL = open_camera(LEFT_CAM_ID)
    capR = open_camera(RIGHT_CAM_ID)

    if capL is None:
        print(f"❌ Could not open LEFT camera (index {LEFT_CAM_ID}). Try 0, 1, 2, or 3.")
        return
    if capR is None:
        print(f"❌ Could not open RIGHT camera (index {RIGHT_CAM_ID}). Try 0, 1, 2, or 3.")
        capL.release(); return

    print("Warming up…")
    flush(capL, capR, n=30)
    time.sleep(0.5)

    retL, fL, retR, fR = sync_grab(capL, capR)
    if not (retL and retR):
        print("❌ Could not read initial frames.")
        capL.release(); capR.release(); return

    H_full, W_full = fL.shape[:2]
    print(f"  Resolution: {W_full}×{H_full}\n")

    maps_l, maps_r = build_rectify_maps(K_l, D_l, K_r, D_r, R1, R2, P1, P2,
                                        (W_full, H_full))
    matcher = build_stereo_matcher()
    scale_x = W_full / DISP_W
    scale_y = H_full / DISP_H

    WIN = "Stereo YOLO Distance  |  Q=quit"
    fps_t, fps_count, fps_display = time.time(), 0, 0.0

    print("Running… Press Q to quit.")

    while True:
        retL, frameL, retR, frameR = sync_grab(capL, capR)
        if not (retL and retR):
            time.sleep(0.05); continue

        rectL = cv2.remap(frameL, maps_l[0], maps_l[1], cv2.INTER_LINEAR)
        rectR = cv2.remap(frameR, maps_r[0], maps_r[1], cv2.INTER_LINEAR)

        grayL     = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
        grayR     = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)
        depth_map = compute_depth_map(grayL, grayR, matcher, Q)

        results = None
        if model is not None:
            results = model(rectL, conf=CONF_THRESH, verbose=False)[0]

        disp_left = cv2.resize(rectL, (DISP_W, DISP_H))
        if results is not None:
            disp_left = draw_detections(disp_left, results, depth_map, scale_x, scale_y)

        depth_panel       = colorize_disparity(depth_map, (DISP_W // 2, DISP_H // 2))
        disp_right_small  = cv2.resize(rectR, (DISP_W // 2, DISP_H // 2))

        fps_count += 1
        if time.time() - fps_t >= 1.0:
            fps_display = fps_count / (time.time() - fps_t)
            fps_count   = 0
            fps_t       = time.time()

        cv2.putText(disp_left,  f"FPS: {fps_display:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(disp_left,  "LEFT (rectified)",  (10, DISP_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
        cv2.putText(depth_panel, "Depth map", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(disp_right_small, "RIGHT (rectified)", (5, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        combined = np.hstack([disp_left, np.vstack([depth_panel, disp_right_small])])
        cv2.imshow(WIN, combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Quitting.")
            break

    capL.release()
    capR.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()