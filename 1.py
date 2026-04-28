import cv2
import numpy as np
import pickle
import time

# ── CONFIG ────────────────────────────────────────────────
LEFT_CAM_ID   = 0
RIGHT_CAM_ID  = 2
CALIB_FILE    = "calibration_data/stereo_calib.npz"  # or "stereo_calibration.pkl"
YOLO_WEIGHTS  = "yolo11n.pt"
CONF_THRESH   = 0.4
DISP_W, DISP_H = 960, 540

NUM_DISPARITIES = 96
BLOCK_SIZE      = 9
DEPTH_MAX_MM    = 10000          # 10 m max
MIN_VALID_PX    = 8
SCALE_FIX       = 10.0           # fixes 10x scale from SQUARE_SIZE=9.0mm calibration
# ─────────────────────────────────────────────────────────

from ultralytics import YOLO


# ── 1. Load calibration ───────────────────────────────────
def load_calib(path):
    if path.endswith(".pkl"):
        with open(path, "rb") as f:
            d = pickle.load(f)
        map_l = (d["left_map_x"],  d["left_map_y"])
        map_r = (d["right_map_x"], d["right_map_y"])
        Q     = d["Q"]
        cal_w, cal_h = d["image_size"]

    else:  # .npz
        d = np.load(path)
        Q        = d["Q"]
        K_l, D_l = d["K_l"], d["D_l"]
        K_r, D_r = d["K_r"], d["D_r"]
        R1, R2   = d["R1"],  d["R2"]
        P1, P2   = d["P1"],  d["P2"]

        # Must match resolution used during capture
        img_size = d["image_size"]
        cal_w, cal_h = int(img_size[0]), int(img_size[1])
        print(f"   Calibration image size: {cal_w}x{cal_h}")
 

        mL1, mL2 = cv2.initUndistortRectifyMap(
            K_l, D_l, R1, P1, (cal_w, cal_h), cv2.CV_16SC2)
        mR1, mR2 = cv2.initUndistortRectifyMap(
            K_r, D_r, R2, P2, (cal_w, cal_h), cv2.CV_16SC2)
        map_l = (mL1, mL2)
        map_r = (mR1, mR2)

    print(f"✅ Loaded: {path}")
    print(f"   Resolution : {cal_w}x{cal_h}")
    print(f"   Q matrix   :\n{Q}")
    return map_l, map_r, Q, int(cal_w), int(cal_h)


# ── 2. Camera open ────────────────────────────────────────
def open_camera(cam_id, w, h):
    for backend, name in [
        (cv2.CAP_DSHOW, "DSHOW"),
        (cv2.CAP_MSMF,  "MSMF"),
        (cv2.CAP_ANY,   "AUTO"),
    ]:
        cap = cv2.VideoCapture(cam_id, backend)
        if not cap.isOpened():
            continue
        cap.set(cv2.CAP_PROP_FOURCC,       cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS,          30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)
        ok, _ = cap.read()
        if ok:
            print(f"  ✅ Camera {cam_id} opened via {name}")
            return cap
        cap.release()
    return None


def sync_grab(cL, cR):
    cL.grab(); cR.grab()
    rL, fL = cL.retrieve()
    rR, fR = cR.retrieve()
    return rL, fL, rR, fR


def flush(cL, cR, n=30):
    for _ in range(n):
        cL.grab(); cR.grab()


# ── 3. Stereo matcher ─────────────────────────────────────
def build_matcher():
    p1 = 8  * 3 * BLOCK_SIZE ** 2
    p2 = 32 * 3 * BLOCK_SIZE ** 2
    return cv2.StereoSGBM_create(
        minDisparity      = 0,
        numDisparities    = NUM_DISPARITIES,
        blockSize         = BLOCK_SIZE,
        P1                = p1,
        P2                = p2,
        disp12MaxDiff     = 1,
        uniquenessRatio   = 10,
        speckleWindowSize = 100,
        speckleRange      = 32,
        preFilterCap      = 63,
        mode = cv2.STEREO_SGBM_MODE_SGBM_3WAY
    )


# ── 4. Depth map ──────────────────────────────────────────
def get_depth_map(gL, gR, matcher, Q):
    disp  = np.abs(matcher.compute(gL, gR).astype(np.float32) / 16.0)
    pts   = cv2.reprojectImageTo3D(disp, Q)
    depth = np.abs(pts[:, :, 2]) / SCALE_FIX   # fix 10x calibration scale
    depth[disp <= 0.1]          = np.nan
    depth[depth > DEPTH_MAX_MM] = np.nan
    return depth


# ── 5. Depth sampling inside bounding box ────────────────
def box_depth_mm(depth, x1, y1, x2, y2):
    H, W = depth.shape
    x1, x2 = max(0, x1), min(W, x2)
    y1, y2 = max(0, y1), min(H, y2)
    if x2 <= x1 or y2 <= y1:
        return float("nan")

    # Try inner 60% of box first (avoids background bleed at edges)
    iw, ih = x2 - x1, y2 - y1
    ix1, ix2 = x1 + iw // 5, x2 - iw // 5
    iy1, iy2 = y1 + ih // 5, y2 - ih // 5
    for rx1, rx2, ry1, ry2 in [(ix1, ix2, iy1, iy2), (x1, x2, y1, y2)]:
        v = depth[ry1:ry2, rx1:rx2]
        v = v[np.isfinite(v)]
        if len(v) >= MIN_VALID_PX:
            return float(np.median(v))
    return float("nan")


# ── 6. Draw detections ────────────────────────────────────
COLORS = [
    (0, 255, 0), (0, 180, 255), (255, 80, 0),
    (200, 0, 255), (0, 220, 180), (255, 220, 0),
]

def draw(frame, results, depth, sx, sy):
    H, W = depth.shape
    for i, box in enumerate(results.boxes):
        bx1, by1, bx2, by2 = map(int, box.xyxy[0])
        conf  = float(box.conf[0])
        label = results.names[int(box.cls[0])]
        color = COLORS[i % len(COLORS)]

        # Map display coords → full-res depth map coords
        dx1 = max(0, min(W, int(bx1 * sx)))
        dy1 = max(0, min(H, int(by1 * sy)))
        dx2 = max(0, min(W, int(bx2 * sx)))
        dy2 = max(0, min(H, int(by2 * sy)))

        dist_mm = box_depth_mm(depth, dx1, dy1, dx2, dy2)

        # Bounding box
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)

        # Label + distance
        if np.isfinite(dist_mm):
            txt = f"{label} {conf:.0%}  {dist_mm / 1000:.2f} m"
        else:
            txt = f"{label} {conf:.0%}  -- m"

        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        cv2.rectangle(frame, (bx1, by1 - th - 10), (bx1 + tw + 6, by1), color, -1)
        cv2.putText(frame, txt, (bx1 + 3, by1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 2)
    return frame


def depth_colormap(depth, size):
    d  = np.nan_to_num(np.clip(depth, 0, 8000))
    u8 = cv2.normalize(d, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.resize(cv2.applyColorMap(u8, cv2.COLORMAP_TURBO), size)


# ── 7. Main ───────────────────────────────────────────────
def main():
    # Load calibration
    map_l, map_r, Q, cal_w, cal_h = load_calib(CALIB_FILE)

    # Load YOLO
    print(f"\nLoading YOLO ({YOLO_WEIGHTS})…")
    model = YOLO(YOLO_WEIGHTS)
    print("  ✅ YOLO ready")

    # Open cameras at calibration resolution
    print(f"\nOpening cameras at {cal_w}×{cal_h}…")
    capL = open_camera(LEFT_CAM_ID, cal_w, cal_h)
    capR = open_camera(RIGHT_CAM_ID, cal_w, cal_h)

    if capL is None:
        print(f"❌ LEFT camera (id={LEFT_CAM_ID}) failed. Try 0,1,2,3."); return
    if capR is None:
        print(f"❌ RIGHT camera (id={RIGHT_CAM_ID}) failed. Try 0,1,2,3.")
        capL.release(); return

    flush(capL, capR)
    time.sleep(0.3)

    # Verify actual frame size
    _, fL, _, _ = sync_grab(capL, capR)
    cam_h, cam_w = fL.shape[:2]
    print(f"  Camera frames : {cam_w}×{cam_h}")

    # Rescale maps if camera res differs from calibration res
    if (cam_w, cam_h) != (cal_w, cal_h):
        print(f"  ⚠  Rescaling maps {cal_w}×{cal_h} → {cam_w}×{cam_h}")
        rx, ry = cam_w / cal_w, cam_h / cal_h
        map_l = (cv2.resize(map_l[0], (cam_w, cam_h)) * rx,
                 cv2.resize(map_l[1], (cam_w, cam_h)) * ry)
        map_r = (cv2.resize(map_r[0], (cam_w, cam_h)) * rx,
                 cv2.resize(map_r[1], (cam_w, cam_h)) * ry)

    matcher = build_matcher()
    sx = cam_w / DISP_W
    sy = cam_h / DISP_H

    WIN = "Stereo YOLO Distance  |  Q = quit"
    t0, fc, fps = time.time(), 0, 0.0
    print("\nRunning — press Q to quit\n")

    while True:
        retL, frameL, retR, frameR = sync_grab(capL, capR)
        if not (retL and retR):
            time.sleep(0.05); continue

        # Rectify both frames
        rectL = cv2.remap(frameL, map_l[0], map_l[1], cv2.INTER_LINEAR)
        rectR = cv2.remap(frameR, map_r[0], map_r[1], cv2.INTER_LINEAR)

        # Depth map at full resolution
        gL    = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
        gR    = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)
        depth = get_depth_map(gL, gR, matcher, Q)

        # YOLO on display-size left frame
        disp_left = cv2.resize(rectL, (DISP_W, DISP_H))
        results   = model(disp_left, conf=CONF_THRESH, verbose=False)[0]
        disp_left = draw(disp_left, results, depth, sx, sy)

        # Side panel: depth colormap (top) + right camera (bottom)
        half = (DISP_W // 2, DISP_H // 2)
        side = np.vstack([depth_colormap(depth, half),
                          cv2.resize(rectR, half)])

        # ── Overlays ──
        fc += 1
        if time.time() - t0 >= 1.0:
            fps = fc / (time.time() - t0)
            fc  = 0
            t0  = time.time()

        valid_pct = 100 * np.isfinite(depth).sum() / depth.size
        cx, cy    = cam_w // 2, cam_h // 2
        cd        = depth[cy, cx] if np.isfinite(depth[cy, cx]) else float("nan")

        cv2.putText(disp_left, f"FPS: {fps:.1f}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(disp_left, f"Valid depth: {valid_pct:.1f}%",
                    (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(disp_left,
                    f"Center: {cd/1000:.2f} m" if np.isfinite(cd) else "Center: --",
                    (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(disp_left, "LEFT (rectified)",
                    (10, DISP_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)
        cv2.putText(side[:DISP_H // 2], "Depth map",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(side[DISP_H // 2:], "RIGHT (rectified)",
                    (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1)

        cv2.imshow(WIN, np.hstack([disp_left, side]))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    capL.release()
    capR.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()