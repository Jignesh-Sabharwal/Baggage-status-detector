# pyrefly: ignore [missing-import]
import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


IDLE = "IDLE"
LOADING = "LOADING"
UNLOADING = "UNLOADING"
MOVING_STATES = {LOADING, UNLOADING}
STATUS_COLORS = {
    LOADING: (0, 220, 0),
    UNLOADING: (0, 140, 255),
    IDLE: (150, 150, 150),
}


def distance(p1, p2):
    """Euclidean distance between two image points."""
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    return float(np.hypot(dx, dy))


@dataclass
class FlowStats:
    vx: float = 0.0
    vy: float = 0.0
    confidence: float = 0.0
    foreground_pixels: int = 0
    motion_pixels: int = 0


@dataclass
class EventRecord:
    event_id: int
    event_type: str
    timestamp_str: str
    frame_number: int
    video_file: str
    screenshot_path: str
    flow_x_mean: float
    flow_y_mean: float
    confidence: float
    foreground_pixels: int
    motion_pixels: int
    baggage_blob_count: int


class TrackedObject:
    """Small centroid tracker, matching the style of the reference script."""

    def __init__(self, obj_id, centroid, bbox, frame_idx):
        self.id = obj_id
        self.centroids = [centroid]
        self.bboxes = [bbox]
        self.frame_indices = [frame_idx]
        self.frames_visible = 1
        self.frames_missing = 0


def timestamp_from_frame(frame_number, fps):
    seconds = frame_number / fps if fps else 0.0
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"


def make_gamma_lut(gamma):
    if gamma == 1.0:
        return None
    inv_gamma = 1.0 / gamma
    return np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")


def odd_kernel(value, minimum=1):
    value = max(minimum, int(value))
    if value % 2 == 0:
        value += 1
    return value


def select_belt_roi(frame):
    """Interactive polygon ROI selector."""
    clone = frame.copy()
    h, w = frame.shape[:2]
    points = []
    mouse_pos = [w // 2, h // 2]

    def draw_state():
        out = clone.copy()
        for i, point in enumerate(points):
            cv2.circle(out, point, 5, (0, 220, 255), -1)
            if i > 0:
                cv2.line(out, points[i - 1], point, (0, 220, 255), 2)

        if len(points) >= 3:
            cv2.line(out, points[-1], points[0], (0, 220, 255), 1)
            pts = np.array(points, dtype=np.int32)
            overlay = out.copy()
            cv2.fillPoly(overlay, [pts], (0, 180, 255))
            cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)

        mx, my = mouse_pos
        if points:
            cv2.line(out, points[-1], (mx, my), (100, 220, 255), 1)

        cv2.line(out, (mx, 0), (mx, h), (0, 255, 255), 1)
        cv2.line(out, (0, my), (w, my), (0, 255, 255), 1)
        cv2.putText(out, f"({mx},{my})", (mx + 6, my - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(out, f"Points: {len(points)}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2)
        cv2.putText(
            out,
            "Left-click=add  Right-click=undo  ENTER=confirm  R=reset  C=full frame",
            (8, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
        )
        cv2.imshow("Select Belt ROI", out)

    def on_mouse(event, mx, my, _flags, _param):
        mouse_pos[0], mouse_pos[1] = mx, my
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((mx, my))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
        draw_state()

    cv2.namedWindow("Select Belt ROI", cv2.WINDOW_NORMAL)
    draw_state()
    cv2.setMouseCallback("Select Belt ROI", on_mouse)

    confirmed = False
    while True:
        draw_state()
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and len(points) >= 3:
            confirmed = True
            break
        if key in (ord("r"), ord("R")):
            points.clear()
        elif key in (ord("c"), ord("C")):
            break
        elif key == 27:
            break

    cv2.destroyWindow("Select Belt ROI")
    if confirmed and len(points) >= 3:
        return np.array(points, dtype=np.int32)
    return None


def select_belt_line(frame):
    """Interactive two-point conveyor belt center-line selector."""
    clone = frame.copy()
    h, w = frame.shape[:2]
    points = []
    mouse_pos = [w // 2, h // 2]

    def draw_state():
        out = clone.copy()
        for point in points:
            cv2.circle(out, point, 5, (255, 255, 0), -1)

        if len(points) == 1:
            cv2.line(out, points[0], tuple(mouse_pos), (255, 255, 0), 2)
        elif len(points) == 2:
            cv2.line(out, points[0], points[1], (255, 255, 0), 2)

        mx, my = mouse_pos
        cv2.line(out, (mx, 0), (mx, h), (0, 255, 255), 1)
        cv2.line(out, (0, my), (w, my), (0, 255, 255), 1)
        cv2.putText(out, f"({mx},{my})", (mx + 6, my - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(out, f"Belt line points: {len(points)}/2", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        cv2.putText(
            out,
            "Left-click=add point  Right-click=undo  ENTER=confirm  R=reset  C=skip",
            (8, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
        )
        cv2.imshow("Select Belt Line", out)

    def on_mouse(event, mx, my, _flags, _param):
        mouse_pos[0], mouse_pos[1] = mx, my
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(points) < 2:
                points.append((mx, my))
            else:
                points[1] = (mx, my)
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
        draw_state()

    cv2.namedWindow("Select Belt Line", cv2.WINDOW_NORMAL)
    draw_state()
    cv2.setMouseCallback("Select Belt Line", on_mouse)

    confirmed = False
    while True:
        draw_state()
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and len(points) == 2:
            confirmed = True
            break
        if key in (ord("r"), ord("R")):
            points.clear()
        elif key in (ord("c"), ord("C")):
            break
        elif key == 27:
            break

    cv2.destroyWindow("Select Belt Line")
    if confirmed and len(points) == 2:
        return [float(points[0][0]), float(points[0][1]), float(points[1][0]), float(points[1][1])]
    return None


def roi_rect_to_poly(roi_rect):
    x, y, w, h = roi_rect
    return np.array([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], dtype=np.int32)


def load_roi_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        points = json.load(handle)
    roi_poly = np.array(points, dtype=np.int32)
    if roi_poly.ndim != 2 or roi_poly.shape[0] < 3 or roi_poly.shape[1] != 2:
        raise ValueError(f"Invalid ROI polygon in {path}")
    return roi_poly


def resolve_roi(frame, event_dir, video_name, roi_rect=None, no_interactive=False):
    roi_file = event_dir / "roi.json"
    legacy_roi_file = event_dir / video_name / "roi.json"
    roi_poly = None
    source = "full frame"

    if roi_rect is not None:
        roi_poly = roi_rect_to_poly(roi_rect)
        source = "command line"
        with open(roi_file, "w", encoding="utf-8") as handle:
            json.dump(roi_poly.tolist(), handle, indent=2)
    elif roi_file.exists():
        roi_poly = load_roi_json(roi_file)
        source = str(roi_file)
    elif legacy_roi_file.exists():
        roi_poly = load_roi_json(legacy_roi_file)
        source = str(legacy_roi_file)
        with open(roi_file, "w", encoding="utf-8") as handle:
            json.dump(roi_poly.tolist(), handle, indent=2)
    elif not no_interactive:
        roi_poly = select_belt_roi(frame)
        if roi_poly is not None:
            source = "interactive"
            with open(roi_file, "w", encoding="utf-8") as handle:
                json.dump(roi_poly.tolist(), handle, indent=2)

    if roi_poly is None:
        return None, None, source

    roi_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(roi_mask, [roi_poly], 255)
    return roi_poly, roi_mask, source


def load_belt_line_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        values = json.load(handle)
    if len(values) != 4:
        raise ValueError(f"Invalid belt line in {path}; expected [x1, y1, x2, y2]")
    return [float(value) for value in values]


def resolve_belt_line(frame, event_dir, video_name, belt_line=None, select_line=False, no_interactive=False):
    line_file = event_dir / "belt_line.json"
    legacy_line_file = event_dir / video_name / "belt_line.json"

    if belt_line is not None:
        values = [float(value) for value in belt_line]
        with open(line_file, "w", encoding="utf-8") as handle:
            json.dump(values, handle, indent=2)
        return values, "command line"

    if line_file.exists() and not select_line:
        return load_belt_line_json(line_file), str(line_file)

    if legacy_line_file.exists() and not select_line:
        values = load_belt_line_json(legacy_line_file)
        with open(line_file, "w", encoding="utf-8") as handle:
            json.dump(values, handle, indent=2)
        return values, str(legacy_line_file)

    if select_line and not no_interactive:
        values = select_belt_line(frame)
        if values is not None:
            with open(line_file, "w", encoding="utf-8") as handle:
                json.dump(values, handle, indent=2)
            return values, "interactive"

    return None, "not set"


def apply_light_normalization(frame, light_norm, night_mode, clahe_clip_limit, clahe_tile_grid):
    if light_norm == "none":
        return frame
    if light_norm == "auto_clahe" and not night_mode:
        return frame

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)

    if light_norm in ("clahe", "auto_clahe"):
        tile = max(1, int(clahe_tile_grid))
        clahe = cv2.createCLAHE(clipLimit=float(clahe_clip_limit), tileGridSize=(tile, tile))
        l_chan = clahe.apply(l_chan)
    elif light_norm == "equalize":
        l_chan = cv2.equalizeHist(l_chan)
    else:
        raise ValueError(f"Unsupported light_norm: {light_norm}")

    return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)


def apply_denoise(frame, denoise, blur_kernel, bilateral_d, bilateral_sigma_color, bilateral_sigma_space):
    if denoise == "none":
        return frame
    if denoise == "gaussian":
        kernel = odd_kernel(blur_kernel, minimum=3)
        return cv2.GaussianBlur(frame, (kernel, kernel), 0)
    if denoise == "median":
        kernel = odd_kernel(blur_kernel, minimum=3)
        return cv2.medianBlur(frame, kernel)
    if denoise == "bilateral":
        return cv2.bilateralFilter(
            frame,
            max(1, int(bilateral_d)),
            float(bilateral_sigma_color),
            float(bilateral_sigma_space),
        )
    raise ValueError(f"Unsupported denoise filter: {denoise}")


def preprocess_frame(
    frame,
    gamma_lut,
    night_threshold,
    use_clahe=True,
    always_clahe=False,
    light_norm="auto_clahe",
    clahe_clip_limit=2.5,
    clahe_tile_grid=8,
    denoise="gaussian",
    blur_kernel=5,
    bilateral_d=7,
    bilateral_sigma_color=50,
    bilateral_sigma_space=50,
):
    work = frame.copy()
    if gamma_lut is not None:
        work = cv2.LUT(work, gamma_lut)

    gray_raw = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray_raw))
    night_mode = brightness < night_threshold

    if not use_clahe and light_norm == "auto_clahe":
        light_norm = "none"
    if always_clahe and light_norm == "auto_clahe":
        light_norm = "clahe"

    work = apply_light_normalization(work, light_norm, night_mode, clahe_clip_limit, clahe_tile_grid)
    work = apply_denoise(work, denoise, blur_kernel, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    return work, gray, brightness, night_mode


class FrameDifferencer:
    def __init__(self, threshold):
        self.threshold = float(threshold)
        self.prev_gray = None

    def apply(self, gray):
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            return np.zeros_like(gray)
        diff = cv2.absdiff(gray, self.prev_gray)
        self.prev_gray = gray.copy()
        _, mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        return mask


def create_background_model(bg_subtractor, bg_history, var_threshold, detect_shadows, knn_dist2_threshold, frame_diff_threshold):
    if bg_subtractor == "mog2":
        return cv2.createBackgroundSubtractorMOG2(
            history=bg_history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
    if bg_subtractor == "knn":
        return cv2.createBackgroundSubtractorKNN(
            history=bg_history,
            dist2Threshold=float(knn_dist2_threshold),
            detectShadows=detect_shadows,
        )
    if bg_subtractor == "frame_diff":
        return FrameDifferencer(frame_diff_threshold)
    raise ValueError(f"Unsupported bg_subtractor: {bg_subtractor}")


def build_foreground_mask(
    gray,
    background_model,
    roi_mask,
    erode_kernel,
    morphology="open_close",
    open_kernel_size=5,
    close_kernel_size=9,
    dilate_iterations=1,
    apply_roi_mask=False,
):
    fg_mask = background_model.apply(gray)
    _, mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

    if apply_roi_mask and roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)

    open_k = odd_kernel(open_kernel_size, minimum=1)
    close_k = odd_kernel(close_kernel_size, minimum=1)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))

    if morphology == "open":
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    elif morphology == "close":
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    elif morphology == "open_close":
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    elif morphology == "close_open":
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    elif morphology != "none":
        raise ValueError(f"Unsupported morphology: {morphology}")

    if erode_kernel > 1:
        erode_kernel = odd_kernel(erode_kernel, minimum=1)
        erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_kernel, erode_kernel))
        mask = cv2.erode(mask, erode, iterations=1)

    if dilate_iterations > 0:
        mask = cv2.dilate(mask, open_kernel, iterations=int(dilate_iterations))

    if apply_roi_mask and roi_mask is not None:
        mask = cv2.bitwise_and(mask, roi_mask)
    return mask


def contour_solidity(contour):
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area <= 0:
        return 0.0
    return cv2.contourArea(contour) / hull_area


def blob_passes_filters(area, bbox, solidity, min_area, max_area, max_aspect, min_solidity):
    if area < min_area or area > max_area:
        return False
    _x, _y, w, h = bbox
    if w <= 0 or h <= 0:
        return False
    aspect = max(w, h) / max(1, min(w, h))
    if aspect > max_aspect:
        return False
    if solidity < min_solidity:
        return False
    return True


def contour_orientation(contour):
    rect = cv2.minAreaRect(contour)
    (_cx, _cy), (width, height), angle = rect
    if width <= 0 or height <= 0:
        return 0.0, 1.0
    if width < height:
        angle += 90
    normalized_angle = angle % 180
    rotated_aspect = max(width, height) / max(1e-6, min(width, height))
    return float(normalized_angle), float(rotated_aspect)


def angle_difference_180(angle_a, angle_b):
    diff = abs((angle_a % 180) - (angle_b % 180))
    return min(diff, 180 - diff)


def make_blob(contour, bbox, area, solidity):
    _x, _y, w, h = bbox
    aspect = max(w, h) / max(1, min(w, h))
    angle, rotated_aspect = contour_orientation(contour)
    return {
        "contour": contour,
        "bbox": bbox,
        "area": float(area),
        "aspect": float(aspect),
        "solidity": float(solidity),
        "angle": angle,
        "rotated_aspect": rotated_aspect,
    }


def extract_contour_blobs(mask, min_area, max_area, max_aspect, min_solidity):
    contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kept = []
    baggage_mask = np.zeros_like(mask)

    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        solidity = contour_solidity(contour)
        bbox = (x, y, w, h)
        if not blob_passes_filters(area, bbox, solidity, min_area, max_area, max_aspect, min_solidity):
            continue

        kept.append(make_blob(contour, bbox, area, solidity))
        cv2.drawContours(baggage_mask, [contour], -1, 255, thickness=cv2.FILLED)

    return kept, baggage_mask


def extract_component_blobs(mask, min_area, max_area, max_aspect, min_solidity):
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = []
    baggage_mask = np.zeros_like(mask)

    for label in range(1, count):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        area = float(stats[label, cv2.CC_STAT_AREA])
        component_mask = np.uint8(labels == label) * 255
        contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        solidity = contour_solidity(contour)
        bbox = (x, y, w, h)
        if not blob_passes_filters(area, bbox, solidity, min_area, max_area, max_aspect, min_solidity):
            continue

        kept.append(make_blob(contour, bbox, area, solidity))
        baggage_mask[labels == label] = 255

    return kept, baggage_mask


def extract_dbscan_blobs(mask, min_area, max_area, max_aspect, min_solidity, eps, min_samples, max_points):
    try:
        from sklearn.cluster import DBSCAN
    except ImportError as exc:
        raise RuntimeError("DBSCAN blob method requires scikit-learn. Run: pip install scikit-learn") from exc

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [], np.zeros_like(mask)

    points = np.column_stack((xs, ys))
    if len(points) > max_points:
        step = int(np.ceil(len(points) / max_points))
        points = points[::step]

    labels = DBSCAN(eps=float(eps), min_samples=int(min_samples)).fit_predict(points)
    kept = []
    baggage_mask = np.zeros_like(mask)

    for label in sorted(set(labels)):
        if label == -1:
            continue
        cluster_points = points[labels == label]
        if len(cluster_points) == 0:
            continue
        x_min, y_min = cluster_points.min(axis=0)
        x_max, y_max = cluster_points.max(axis=0)
        bbox = (int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1))

        cluster_mask = np.zeros_like(mask)
        cluster_mask[cluster_points[:, 1], cluster_points[:, 0]] = 255
        contours, _ = cv2.findContours(cluster_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = float(len(cluster_points))
        solidity = contour_solidity(contour)
        if not blob_passes_filters(area, bbox, solidity, min_area, max_area, max_aspect, min_solidity):
            continue

        kept.append(make_blob(contour, bbox, area, solidity))
        cv2.rectangle(baggage_mask, (bbox[0], bbox[1]), (bbox[0] + bbox[2], bbox[1] + bbox[3]), 255, thickness=cv2.FILLED)

    return kept, cv2.bitwise_and(baggage_mask, mask)


def extract_baggage_blobs(
    mask,
    min_area,
    max_area,
    max_aspect,
    min_solidity,
    blob_method="contours",
    dbscan_eps=6.0,
    dbscan_min_samples=12,
    dbscan_max_points=8000,
):
    if blob_method == "contours":
        return extract_contour_blobs(mask, min_area, max_area, max_aspect, min_solidity)
    if blob_method == "components":
        return extract_component_blobs(mask, min_area, max_area, max_aspect, min_solidity)
    if blob_method == "dbscan":
        return extract_dbscan_blobs(
            mask,
            min_area,
            max_area,
            max_aspect,
            min_solidity,
            dbscan_eps,
            dbscan_min_samples,
            dbscan_max_points,
        )
    raise ValueError(f"Unsupported blob_method: {blob_method}")


def point_line_distance(point, line):
    px, py = point
    x1, y1, x2, y2 = line
    dx = x2 - x1
    dy = y2 - y1
    denom = float(np.hypot(dx, dy))
    if denom <= 1e-6:
        return float(np.hypot(px - x1, py - y1))
    return abs(dy * px - dx * py + x2 * y1 - y2 * x1) / denom


def blob_center(blob):
    x, y, w, h = blob["bbox"]
    return x + w / 2.0, y + h / 2.0


def filter_blobs_by_constraints(
    blobs,
    mask_shape,
    roi_poly=None,
    belt_line=None,
    belt_band=35.0,
    belt_angle=None,
    angle_threshold=20.0,
    belt_angle_min_aspect=1.2,
    reject_upright=False,
    upright_ratio=1.6,
    upright_min_height=35,
    min_blob_width=0,
    min_blob_height=0,
    max_blob_width=None,
    max_blob_height=None,
):
    kept = []
    filtered_mask = np.zeros(mask_shape, dtype=np.uint8)

    for blob in blobs:
        x, y, w, h = blob["bbox"]
        cx, cy = blob_center(blob)

        if roi_poly is not None:
            inside = cv2.pointPolygonTest(roi_poly, (float(cx), float(cy)), False)
            if inside < 0:
                continue
        if belt_line is not None and point_line_distance((cx, cy), belt_line) > belt_band:
            continue
        if belt_angle is not None and blob.get("rotated_aspect", 1.0) >= belt_angle_min_aspect:
            if angle_difference_180(blob.get("angle", 0.0), belt_angle) > angle_threshold:
                continue
        if w < min_blob_width or h < min_blob_height:
            continue
        if max_blob_width is not None and w > max_blob_width:
            continue
        if max_blob_height is not None and h > max_blob_height:
            continue
        if reject_upright and h >= upright_min_height and h / max(1, w) >= upright_ratio:
            continue

        kept.append(blob)
        contour = blob.get("contour")
        if contour is not None:
            cv2.drawContours(filtered_mask, [contour], -1, 255, thickness=cv2.FILLED)
        else:
            cv2.rectangle(filtered_mask, (x, y), (x + w, y + h), 255, thickness=cv2.FILLED)

    return kept, filtered_mask


def compute_flow_stats(prev_gray, gray, baggage_mask, motion_threshold, min_motion_pixels):
    if prev_gray is None or baggage_mask is None:
        return FlowStats()

    foreground_pixels = int(np.count_nonzero(baggage_mask))
    if foreground_pixels == 0:
        return FlowStats(foreground_pixels=0)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=7,
        poly_sigma=1.5,
        flags=0,
    )
    flow_x = flow[..., 0]
    flow_y = flow[..., 1]
    magnitude = cv2.magnitude(flow_x, flow_y)
    significant = (baggage_mask > 0) & (magnitude >= motion_threshold)
    motion_pixels = int(np.count_nonzero(significant))

    if motion_pixels < min_motion_pixels:
        return FlowStats(foreground_pixels=foreground_pixels, motion_pixels=motion_pixels)

    xs = flow_x[significant]
    ys = flow_y[significant]
    vx = float(np.median(xs))
    vy = float(np.median(ys))

    if abs(vx) < 1e-6:
        sign_agreement = 0.0
    elif vx > 0:
        sign_agreement = float(np.mean(xs > 0))
    else:
        sign_agreement = float(np.mean(xs < 0))

    active_fraction = motion_pixels / max(1, foreground_pixels)
    active_score = min(1.0, active_fraction / 0.20)
    axis_score = abs(vx) / (abs(vx) + abs(vy) + 1e-6)
    confidence = sign_agreement * active_score * (0.5 + 0.5 * axis_score)

    return FlowStats(
        vx=vx,
        vy=vy,
        confidence=float(confidence),
        foreground_pixels=foreground_pixels,
        motion_pixels=motion_pixels,
    )


class MovementStateMachine:
    def __init__(self, confirm_frames, idle_frames):
        self.status = IDLE
        self.candidate = IDLE
        self.candidate_count = 0
        self.idle_count = 0
        self.confirm_frames = max(1, int(confirm_frames))
        self.idle_frames = max(1, int(idle_frames))

    def update(self, candidate):
        previous = self.status

        if candidate in MOVING_STATES:
            self.idle_count = 0
            if candidate == self.candidate:
                self.candidate_count += 1
            else:
                self.candidate = candidate
                self.candidate_count = 1

            if self.candidate_count >= self.confirm_frames:
                self.status = candidate
        else:
            self.idle_count += 1
            self.candidate = IDLE
            self.candidate_count = 0
            if self.idle_count >= self.idle_frames:
                self.status = IDLE

        return self.status, self.status != previous


def candidate_from_flow(stats, direction_threshold, min_confidence):
    if stats.confidence < min_confidence:
        return IDLE
    if stats.vx > direction_threshold:
        return LOADING
    if stats.vx < -direction_threshold:
        return UNLOADING
    return IDLE


def bbox_iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    inter_x1 = max(ax, bx)
    inter_y1 = max(ay, by)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union = aw * ah + bw * bh - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def update_centroid_tracks(
    tracked_objects,
    blobs,
    next_object_id,
    frame_number,
    tracking_method,
    max_distance,
    min_iou,
    max_missing,
    min_frames_visible,
    min_displacement,
    direction_threshold,
    movement_belt_angle=None,
    angle_threshold=20.0,
):
    detections = []
    for blob in blobs:
        x, y, w, h = blob["bbox"]
        detections.append((int(x + w / 2), int(y + h / 2), blob))

    costs = []
    for obj_id, obj in tracked_objects.items():
        for det_idx, (cx, cy, _blob) in enumerate(detections):
            if tracking_method == "iou":
                overlap = bbox_iou(obj.bboxes[-1], _blob["bbox"])
                if overlap >= min_iou:
                    costs.append((-overlap, obj_id, det_idx))
            else:
                dist = distance(obj.centroids[-1], (cx, cy))
                if dist < max_distance:
                    costs.append((dist, obj_id, det_idx))
    costs.sort()

    assignments = {}
    matched_objects = set()
    matched_detections = set()
    for _dist, obj_id, det_idx in costs:
        if obj_id not in matched_objects and det_idx not in matched_detections:
            assignments[obj_id] = det_idx
            matched_objects.add(obj_id)
            matched_detections.add(det_idx)

    new_tracked_objects = {}
    active_blobs = []
    recent_dxs = []
    recent_dys = []

    for obj_id, obj in tracked_objects.items():
        det_idx = assignments.get(obj_id)
        if det_idx is None:
            obj.frames_missing += 1
            if obj.frames_missing < max_missing:
                new_tracked_objects[obj_id] = obj
            continue

        cx, cy, blob = detections[det_idx]
        bbox = blob["bbox"]
        obj.centroids.append((cx, cy))
        obj.bboxes.append(bbox)
        obj.frame_indices.append(frame_number)
        obj.frames_visible += 1
        obj.frames_missing = 0
        new_tracked_objects[obj_id] = obj

        total_dx = obj.centroids[-1][0] - obj.centroids[0][0]
        total_dy = obj.centroids[-1][1] - obj.centroids[0][1]
        total_distance = float(np.hypot(total_dx, total_dy))

        lookback = min(10, len(obj.centroids))
        recent_dx = obj.centroids[-1][0] - obj.centroids[-lookback][0]
        recent_dy = obj.centroids[-1][1] - obj.centroids[-lookback][1]
        moving_along_belt = True
        if movement_belt_angle is not None and total_distance > 5:
            move_angle = float(np.degrees(np.arctan2(total_dy, total_dx))) % 180
            moving_along_belt = angle_difference_180(move_angle, movement_belt_angle) <= (angle_threshold + 10)

        if (
            obj.frames_visible >= min_frames_visible
            and total_distance >= min_displacement
            and abs(recent_dx) >= direction_threshold
            and moving_along_belt
        ):
            active_blobs.append(blob)
            recent_dxs.append(float(recent_dx))
            recent_dys.append(float(recent_dy))

    for det_idx, (cx, cy, blob) in enumerate(detections):
        if det_idx in matched_detections:
            continue
        new_tracked_objects[next_object_id] = TrackedObject(next_object_id, (cx, cy), blob["bbox"], frame_number)
        next_object_id += 1

    if not recent_dxs:
        return new_tracked_objects, next_object_id, IDLE, FlowStats(), active_blobs

    avg_dx = float(np.mean(recent_dxs))
    avg_dy = float(np.mean(recent_dys))
    if avg_dx > 0:
        sign_agreement = float(np.mean(np.array(recent_dxs) > 0))
    else:
        sign_agreement = float(np.mean(np.array(recent_dxs) < 0))
    axis_score = abs(avg_dx) / (abs(avg_dx) + abs(avg_dy) + 1e-6)
    confidence = sign_agreement * (0.5 + 0.5 * axis_score)
    stats = FlowStats(
        vx=avg_dx,
        vy=avg_dy,
        confidence=confidence,
        foreground_pixels=len(blobs),
        motion_pixels=len(active_blobs),
    )

    if stats.confidence < 0.5:
        candidate = IDLE
    elif avg_dx > direction_threshold:
        candidate = LOADING
    elif avg_dx < -direction_threshold:
        candidate = UNLOADING
    else:
        candidate = IDLE

    return new_tracked_objects, next_object_id, candidate, stats, active_blobs


def draw_overlay(
    frame,
    status,
    candidate,
    stats,
    blobs,
    roi_poly,
    timestamp,
    frame_number,
    brightness,
    night_mode,
    belt_line=None,
    belt_band=None,
):
    out = frame.copy()
    status_color = STATUS_COLORS[status]

    if roi_poly is not None:
        cv2.polylines(out, [roi_poly], isClosed=True, color=(255, 180, 0), thickness=2)

    if belt_line is not None:
        x1, y1, x2, y2 = [int(v) for v in belt_line]
        cv2.line(out, (x1, y1), (x2, y2), (255, 255, 0), 2)
        if belt_band is not None:
            cv2.putText(
                out,
                f"belt band {belt_band:g}px",
                (max(0, min(x1, x2)), max(14, min(y1, y2) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                1,
            )

    for blob in blobs:
        x, y, w, h = blob["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), status_color, 2)

    h_frame, w_frame = out.shape[:2]
    hud_h = 82
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w_frame, hud_h), (0, 0, 0), thickness=cv2.FILLED)
    cv2.addWeighted(overlay, 0.45, out, 0.55, 0, out)

    cv2.putText(out, f"STATUS: {status}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)
    cv2.putText(
        out,
        f"Candidate: {candidate}  vx={stats.vx:.2f} vy={stats.vy:.2f} conf={stats.confidence:.2f}",
        (10, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (235, 235, 235),
        1,
    )
    mode = "NIGHT" if night_mode else "DAY"
    cv2.putText(
        out,
        f"Time: {timestamp}  Frame: {frame_number}  Blobs: {len(blobs)}  {mode} mean={brightness:.1f}",
        (10, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (215, 215, 215),
        1,
    )

    if status in MOVING_STATES:
        arrow_y = min(h_frame - 18, max(hud_h + 25, h_frame // 2))
        arrow_len = max(45, w_frame // 4)
        center_x = w_frame // 2
        if status == LOADING:
            start = (center_x - arrow_len // 2, arrow_y)
            end = (center_x + arrow_len // 2, arrow_y)
        else:
            start = (center_x + arrow_len // 2, arrow_y)
            end = (center_x - arrow_len // 2, arrow_y)
        cv2.arrowedLine(out, start, end, status_color, 4, tipLength=0.25)

    return out


def write_events(csv_path, json_path, events):
    fieldnames = list(EventRecord.__dataclass_fields__.keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event in events:
            writer.writerow(asdict(event))

    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump([asdict(event) for event in events], handle, indent=2)


def run_status_detector(
    video_path,
    output_dir="pipeline_output",
    mode="centroid",
    tracking_method="centroid",
    min_area=150,
    max_area=100000,
    bg_subtractor="mog2",
    bg_history=200,
    var_threshold=40,
    detect_shadows=True,
    knn_dist2_threshold=400.0,
    frame_diff_threshold=25.0,
    erode_kernel=3,
    morphology="open_close",
    open_kernel=5,
    close_kernel=9,
    dilate_iterations=1,
    motion_threshold=0.6,
    direction_threshold=0.25,
    min_motion_pixels=25,
    min_confidence=0.55,
    confirm_frames=6,
    sustained_secs=None,
    idle_frames=22,
    warmup_frames=None,
    max_distance=60,
    min_iou=0.10,
    max_missing=15,
    min_displacement=15,
    min_event_gap_sec=2.0,
    night_threshold=85.0,
    use_clahe=True,
    always_clahe=False,
    brightness_gamma=1.0,
    light_norm="auto_clahe",
    clahe_clip_limit=2.5,
    clahe_tile_grid=8,
    denoise="gaussian",
    blur_kernel=5,
    bilateral_d=7,
    bilateral_sigma_color=50,
    bilateral_sigma_space=50,
    blob_method="contours",
    dbscan_eps=6.0,
    dbscan_min_samples=12,
    dbscan_max_points=8000,
    belt_line=None,
    select_belt_line_interactive=False,
    belt_band=35.0,
    belt_angle=None,
    angle_threshold=20.0,
    belt_angle_min_aspect=1.2,
    reject_upright=False,
    upright_ratio=1.6,
    upright_min_height=35,
    min_blob_width=0,
    min_blob_height=0,
    max_blob_width=None,
    max_blob_height=None,
    max_aspect=5.0,
    min_solidity=0.45,
    roi=None,
    no_preview=False,
    no_interactive=False,
    write_video=True,
    max_frames=None,
):
    video_path = Path(video_path)
    video_name = video_path.stem
    output_root = Path(output_dir)
    event_dir = output_root if output_root.name == video_name else output_root / video_name
    screenshots_dir = event_dir / "screenshots"
    screenshots_dir.mkdir(parents=True, exist_ok=True)

    csv_path = event_dir / "baggage_events.csv"
    json_path = event_dir / "baggage_events.json"
    log_path = event_dir / "pipeline.log"
    video_out_path = event_dir / "output_annotated.mp4"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if sustained_secs is not None:
        confirm_frames = max(1, int(round(fps * sustained_secs)))
    if warmup_frames is None:
        warmup_frames = max(5, int(round(fps * 2.0)))

    log_handle = open(log_path, "w", encoding="utf-8")

    def log(message):
        print(message)
        log_handle.write(message + "\n")
        log_handle.flush()

    log(f"Running baggage detector on {video_path}")
    log(f"Output directory: {event_dir}")
    log(f"Video: {frame_w}x{frame_h}, fps={fps:.3f}, frames={total_frames}")
    log("Classical CV only: MOG2 background subtraction + contours + centroid/flow motion estimation")
    log("Direction rule: vx > 0 is LOADING, vx < 0 is UNLOADING")
    log(f"Motion mode: {mode}")
    log(f"Preprocess: light_norm={light_norm}, gamma={brightness_gamma}, denoise={denoise}")
    log(f"Background: {bg_subtractor}, shadows={detect_shadows}, morphology={morphology}")
    log(f"Blobs: {blob_method}, tracking={tracking_method}")
    if belt_line is not None:
        log(f"Belt-line filter: line={belt_line}, band={belt_band}px")
    if belt_angle is not None:
        log(f"Belt-angle filter: angle={belt_angle}, threshold={angle_threshold}")
    if reject_upright:
        log(f"Upright rejection: h/w>={upright_ratio}, min_height={upright_min_height}")

    background_model = create_background_model(
        bg_subtractor=bg_subtractor,
        bg_history=bg_history,
        var_threshold=var_threshold,
        detect_shadows=detect_shadows,
        knn_dist2_threshold=knn_dist2_threshold,
        frame_diff_threshold=frame_diff_threshold,
    )
    gamma_lut = make_gamma_lut(brightness_gamma)
    state_machine = MovementStateMachine(confirm_frames=confirm_frames, idle_frames=idle_frames)
    frame_delay = max(1, int(1000 / fps))

    writer = None
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (frame_w, frame_h))
        if not writer.isOpened():
            log("Warning: could not open annotated video writer; continuing without video output")
            writer = None

    events = []
    prev_gray = None
    roi_poly = None
    roi_mask = None
    last_event_frame_by_status = {}
    tracked_objects = {}
    next_object_id = 0
    resolved_belt_angle = float(belt_angle) % 180 if belt_angle is not None else None

    try:
        frame_number = 0
        while True:
            if max_frames is not None and frame_number >= max_frames:
                break

            ret, frame = cap.read()
            if not ret:
                break

            if frame_number == 0:
                roi_poly, roi_mask, roi_source = resolve_roi(
                    frame,
                    event_dir=event_dir,
                    video_name=video_name,
                    roi_rect=roi,
                    no_interactive=no_interactive,
                )
                if roi_poly is None:
                    log("ROI: full frame. For best accuracy, pass --roi X Y W H or draw a polygon interactively.")
                else:
                    log(f"ROI: {roi_source} with {len(roi_poly)} points")

                belt_line, belt_line_source = resolve_belt_line(
                    frame,
                    event_dir=event_dir,
                    video_name=video_name,
                    belt_line=belt_line,
                    select_line=select_belt_line_interactive,
                    no_interactive=no_interactive,
                )
                if belt_line is not None:
                    log(f"Belt line: {belt_line_source} -> {belt_line}")
                    if resolved_belt_angle is None:
                        x1, y1, x2, y2 = belt_line
                        resolved_belt_angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1))) % 180
                        log(f"Belt angle inferred from line: {resolved_belt_angle:.2f}")
                elif select_belt_line_interactive:
                    log("Belt line selection skipped; belt-line filter disabled.")

            processed, gray, brightness, night_mode = preprocess_frame(
                frame,
                gamma_lut=gamma_lut,
                night_threshold=night_threshold,
                use_clahe=use_clahe,
                always_clahe=always_clahe,
                light_norm=light_norm,
                clahe_clip_limit=clahe_clip_limit,
                clahe_tile_grid=clahe_tile_grid,
                denoise=denoise,
                blur_kernel=blur_kernel,
                bilateral_d=bilateral_d,
                bilateral_sigma_color=bilateral_sigma_color,
                bilateral_sigma_space=bilateral_sigma_space,
            )
            fg_mask = build_foreground_mask(
                gray,
                background_model,
                roi_mask,
                erode_kernel=erode_kernel,
                morphology=morphology,
                open_kernel_size=open_kernel,
                close_kernel_size=close_kernel,
                dilate_iterations=dilate_iterations,
                apply_roi_mask=False,
            )
            blobs, baggage_mask = extract_baggage_blobs(
                fg_mask,
                min_area=min_area,
                max_area=max_area,
                max_aspect=max_aspect,
                min_solidity=min_solidity,
                blob_method=blob_method,
                dbscan_eps=dbscan_eps,
                dbscan_min_samples=dbscan_min_samples,
                dbscan_max_points=dbscan_max_points,
            )
            blobs, baggage_mask = filter_blobs_by_constraints(
                blobs,
                fg_mask.shape,
                roi_poly=roi_poly,
                belt_line=belt_line,
                belt_band=belt_band,
                belt_angle=resolved_belt_angle,
                angle_threshold=angle_threshold,
                belt_angle_min_aspect=belt_angle_min_aspect,
                reject_upright=reject_upright,
                upright_ratio=upright_ratio,
                upright_min_height=upright_min_height,
                min_blob_width=min_blob_width,
                min_blob_height=min_blob_height,
                max_blob_width=max_blob_width,
                max_blob_height=max_blob_height,
            )

            timestamp = timestamp_from_frame(frame_number, fps)
            if frame_number < warmup_frames or not blobs:
                if mode == "centroid" and not blobs:
                    kept_tracks = {}
                    for obj_id, obj in tracked_objects.items():
                        obj.frames_missing += 1
                        if obj.frames_missing < max_missing:
                            kept_tracks[obj_id] = obj
                    tracked_objects = kept_tracks
                candidate = IDLE
                stats = FlowStats()
                active_blobs = []
            else:
                if mode == "centroid":
                    (
                        tracked_objects,
                        next_object_id,
                        candidate,
                        stats,
                        active_blobs,
                    ) = update_centroid_tracks(
                        tracked_objects=tracked_objects,
                        blobs=blobs,
                        next_object_id=next_object_id,
                        frame_number=frame_number,
                        tracking_method=tracking_method,
                        max_distance=max_distance,
                        min_iou=min_iou,
                        max_missing=max_missing,
                        min_frames_visible=confirm_frames,
                        min_displacement=min_displacement,
                        direction_threshold=direction_threshold,
                        movement_belt_angle=resolved_belt_angle,
                        angle_threshold=angle_threshold,
                    )
                else:
                    stats = compute_flow_stats(
                        prev_gray=prev_gray,
                        gray=gray,
                        baggage_mask=baggage_mask,
                        motion_threshold=motion_threshold,
                        min_motion_pixels=min_motion_pixels,
                    )
                    candidate = candidate_from_flow(stats, direction_threshold, min_confidence)
                    active_blobs = blobs if candidate in MOVING_STATES else []

            status, changed = state_machine.update(candidate)
            annotated = draw_overlay(
                processed,
                status=status,
                candidate=candidate,
                stats=stats,
                blobs=active_blobs if active_blobs else blobs,
                roi_poly=roi_poly,
                timestamp=timestamp,
                frame_number=frame_number,
                brightness=brightness,
                night_mode=night_mode,
                belt_line=belt_line,
                belt_band=belt_band,
            )

            if changed and status in MOVING_STATES and frame_number >= warmup_frames:
                min_gap_frames = int(round(min_event_gap_sec * fps))
                last_same = last_event_frame_by_status.get(status, -10**9)
                if frame_number - last_same >= min_gap_frames:
                    event_id = len(events) + 1
                    screenshot_name = f"event_{event_id:04d}_{status}_{frame_number:06d}.jpg"
                    screenshot_rel = str(Path("screenshots") / screenshot_name)
                    screenshot_path = screenshots_dir / screenshot_name

                    event_annotated = annotated.copy()
                    cv2.putText(
                        event_annotated,
                        f"EVENT #{event_id}: {status}",
                        (10, max(100, event_annotated.shape[0] - 24)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        STATUS_COLORS[status],
                        2,
                    )
                    cv2.imwrite(str(screenshot_path), event_annotated)

                    event = EventRecord(
                        event_id=event_id,
                        event_type=status,
                        timestamp_str=timestamp,
                        frame_number=frame_number,
                        video_file=str(video_path),
                        screenshot_path=screenshot_rel,
                        flow_x_mean=round(stats.vx, 4),
                        flow_y_mean=round(stats.vy, 4),
                        confidence=round(stats.confidence, 4),
                        foreground_pixels=stats.foreground_pixels,
                        motion_pixels=stats.motion_pixels,
                        baggage_blob_count=len(blobs),
                    )
                    events.append(event)
                    write_events(csv_path, json_path, events)
                    last_event_frame_by_status[status] = frame_number
                    log(f"[EVENT #{event_id}] {status} at {timestamp} frame={frame_number} screenshot={screenshot_path}")

            if writer is not None:
                writer.write(annotated)

            if not no_preview:
                cv2.imshow("Baggage Status Detector", annotated)
                key = cv2.waitKey(frame_delay) & 0xFF
                if key == ord("q"):
                    log("Stopped by user")
                    break

            prev_gray = gray
            frame_number += 1

        write_events(csv_path, json_path, events)
        log(f"Finished. Logged {len(events)} moving events.")
        log(f"CSV: {csv_path}")
        log(f"JSON: {json_path}")
        if writer is not None:
            log(f"Annotated video: {video_out_path}")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        log_handle.close()

    return {
        "event_dir": str(event_dir),
        "csv": str(csv_path),
        "json": str(json_path),
        "events": [asdict(event) for event in events],
    }


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Classical CV baggage conveyor loading/unloading detector")
    parser.add_argument("video", type=str, nargs="?", default=None, help="Path to input video file")
    parser.add_argument("--video", dest="video_flag", type=str, default=None, help="Path to input video file (flag form)")
    parser.add_argument("--output", type=str, default="pipeline_output", help="Root output directory")

    # Motion estimation mode
    parser.add_argument("--mode", choices=("centroid", "flow"), default="centroid",
                        help="Motion estimator: 'centroid' tracks blobs, 'flow' uses dense optical flow")
    parser.add_argument("--tracking-method", choices=("centroid", "iou"), default="centroid",
                        help="How to match detections to tracks")

    # Blob detection
    parser.add_argument("--min-area", type=int, default=150, help="Minimum blob area in pixels")
    parser.add_argument("--max-area", type=int, default=100000, help="Maximum blob area in pixels")
    parser.add_argument("--max-aspect", type=float, default=5.0, help="Maximum aspect ratio for blobs")
    parser.add_argument("--min-solidity", type=float, default=0.45, help="Minimum solidity for blobs")
    parser.add_argument("--blob-method", choices=("contours", "components", "dbscan"), default="contours",
                        help="Blob extraction method")
    parser.add_argument("--dbscan-eps", type=float, default=6.0, help="DBSCAN eps parameter")
    parser.add_argument("--dbscan-min-samples", type=int, default=12, help="DBSCAN min_samples")
    parser.add_argument("--dbscan-max-points", type=int, default=8000, help="DBSCAN max foreground points to sample")

    # Background subtraction
    parser.add_argument("--bg-subtractor", choices=("mog2", "knn", "frame_diff"), default="mog2",
                        help="Background subtraction algorithm")
    parser.add_argument("--bg-history", type=int, default=200, help="Background model history length")
    parser.add_argument("--var-threshold", type=float, default=40, help="MOG2 variance threshold")
    parser.add_argument("--detect-shadows", action="store_true", default=True, help="Enable shadow detection")
    parser.add_argument("--no-detect-shadows", dest="detect_shadows", action="store_false")
    parser.add_argument("--knn-dist2-threshold", type=float, default=400.0, help="KNN dist2 threshold")
    parser.add_argument("--frame-diff-threshold", type=float, default=25.0, help="Frame differencing threshold")

    # Morphology
    parser.add_argument("--erode-kernel", type=int, default=3, help="Erosion kernel size")
    parser.add_argument("--morphology", choices=("none", "open", "close", "open_close", "close_open"),
                        default="open_close", help="Morphology operation sequence")
    parser.add_argument("--open-kernel", type=int, default=5, help="Opening kernel size")
    parser.add_argument("--close-kernel", type=int, default=9, help="Closing kernel size")
    parser.add_argument("--dilate-iterations", type=int, default=1, help="Number of dilation iterations")

    # Flow parameters
    parser.add_argument("--motion-threshold", type=float, default=0.6, help="Minimum optical flow magnitude")
    parser.add_argument("--direction-threshold", type=float, default=0.25, help="Min vx/dx to classify direction")
    parser.add_argument("--min-motion-pixels", type=int, default=25, help="Min motion pixels for flow confidence")
    parser.add_argument("--min-confidence", type=float, default=0.55, help="Min confidence for flow candidate")

    # State machine
    parser.add_argument("--confirm-frames", type=int, default=6, help="Frames to confirm a status change")
    parser.add_argument("--sustained-secs", type=float, default=None,
                        help="Override confirm_frames with seconds (computed from fps)")
    parser.add_argument("--idle-frames", type=int, default=22, help="Frames of no motion before going IDLE")
    parser.add_argument("--warmup-frames", type=int, default=None, help="Frames to skip at start for background model")

    # Tracking parameters
    parser.add_argument("--max-distance", type=float, default=60, help="Max centroid distance for matching")
    parser.add_argument("--min-iou", type=float, default=0.10, help="Min IoU for IoU-based tracking")
    parser.add_argument("--max-missing", type=int, default=15, help="Max consecutive missing frames before dropping track")
    parser.add_argument("--min-displacement", type=float, default=15, help="Min total displacement to confirm track")
    parser.add_argument("--min-event-gap-sec", type=float, default=2.0, help="Min seconds between same-type events")

    # Preprocessing
    parser.add_argument("--night-threshold", type=float, default=85.0, help="Mean brightness below this = night mode")
    parser.add_argument("--use-clahe", action="store_true", default=True, help="Enable CLAHE")
    parser.add_argument("--no-clahe", dest="use_clahe", action="store_false")
    parser.add_argument("--always-clahe", action="store_true", default=False, help="Force CLAHE even in daytime")
    parser.add_argument("--brightness-gamma", type=float, default=1.0, help="Gamma correction (>1 brightens)")
    parser.add_argument("--light-norm", choices=("none", "clahe", "auto_clahe", "equalize"), default="auto_clahe",
                        help="Light normalization method")
    parser.add_argument("--clahe-clip-limit", type=float, default=2.5, help="CLAHE clip limit")
    parser.add_argument("--clahe-tile-grid", type=int, default=8, help="CLAHE tile grid size")
    parser.add_argument("--denoise", choices=("none", "gaussian", "median", "bilateral"), default="gaussian",
                        help="Denoising filter")
    parser.add_argument("--blur-kernel", type=int, default=5, help="Blur kernel size for gaussian/median")
    parser.add_argument("--bilateral-d", type=int, default=7, help="Bilateral filter diameter")
    parser.add_argument("--bilateral-sigma-color", type=float, default=50, help="Bilateral sigma color")
    parser.add_argument("--bilateral-sigma-space", type=float, default=50, help="Bilateral sigma space")

    # Belt constraints
    parser.add_argument("--belt-line", type=float, nargs=4, default=None, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Belt center-line coordinates")
    parser.add_argument("--select-belt-line", action="store_true", default=False,
                        help="Interactively select belt center-line")
    parser.add_argument("--belt-band", type=float, default=35.0, help="Max distance from belt-line in pixels")
    parser.add_argument("--belt-angle", type=float, default=None, help="Expected belt angle in degrees")
    parser.add_argument("--angle-threshold", type=float, default=20.0, help="Max deviation from belt angle")
    parser.add_argument("--belt-angle-min-aspect", type=float, default=1.2,
                        help="Min aspect ratio to apply angle filter")

    # Shape constraints
    parser.add_argument("--reject-upright", action="store_true", default=False, help="Reject tall upright blobs (humans)")
    parser.add_argument("--upright-ratio", type=float, default=1.6, help="Height/width ratio to classify as upright")
    parser.add_argument("--upright-min-height", type=int, default=35, help="Min height to trigger upright check")
    parser.add_argument("--min-blob-width", type=int, default=0, help="Min blob width in pixels")
    parser.add_argument("--min-blob-height", type=int, default=0, help="Min blob height in pixels")
    parser.add_argument("--max-blob-width", type=int, default=None, help="Max blob width in pixels")
    parser.add_argument("--max-blob-height", type=int, default=None, help="Max blob height in pixels")

    # ROI
    parser.add_argument("--roi", type=int, nargs=4, default=None, metavar=("X", "Y", "W", "H"),
                        help="ROI rectangle (converted to polygon)")

    # Display and output
    parser.add_argument("--no-preview", action="store_true", default=False, help="Disable live preview window")
    parser.add_argument("--no-interactive", action="store_true", default=False, help="Disable all interactive prompts")
    parser.add_argument("--write-video", action="store_true", default=True, help="Write annotated output video")
    parser.add_argument("--no-write-video", dest="write_video", action="store_false")
    parser.add_argument("--max-frames", type=int, default=None, help="Process at most N frames (for testing)")

    return parser


if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()

    # Resolve video path from positional or flag argument
    video = args.video or args.video_flag
    if video is None:
        parser.error("Please provide a video path as a positional argument or via --video")

    run_status_detector(
        video_path=video,
        output_dir=args.output,
        mode=args.mode,
        tracking_method=args.tracking_method,
        min_area=args.min_area,
        max_area=args.max_area,
        bg_subtractor=args.bg_subtractor,
        bg_history=args.bg_history,
        var_threshold=args.var_threshold,
        detect_shadows=args.detect_shadows,
        knn_dist2_threshold=args.knn_dist2_threshold,
        frame_diff_threshold=args.frame_diff_threshold,
        erode_kernel=args.erode_kernel,
        morphology=args.morphology,
        open_kernel=args.open_kernel,
        close_kernel=args.close_kernel,
        dilate_iterations=args.dilate_iterations,
        motion_threshold=args.motion_threshold,
        direction_threshold=args.direction_threshold,
        min_motion_pixels=args.min_motion_pixels,
        min_confidence=args.min_confidence,
        confirm_frames=args.confirm_frames,
        sustained_secs=args.sustained_secs,
        idle_frames=args.idle_frames,
        warmup_frames=args.warmup_frames,
        max_distance=args.max_distance,
        min_iou=args.min_iou,
        max_missing=args.max_missing,
        min_displacement=args.min_displacement,
        min_event_gap_sec=args.min_event_gap_sec,
        night_threshold=args.night_threshold,
        use_clahe=args.use_clahe,
        always_clahe=args.always_clahe,
        brightness_gamma=args.brightness_gamma,
        light_norm=args.light_norm,
        clahe_clip_limit=args.clahe_clip_limit,
        clahe_tile_grid=args.clahe_tile_grid,
        denoise=args.denoise,
        blur_kernel=args.blur_kernel,
        bilateral_d=args.bilateral_d,
        bilateral_sigma_color=args.bilateral_sigma_color,
        bilateral_sigma_space=args.bilateral_sigma_space,
        blob_method=args.blob_method,
        dbscan_eps=args.dbscan_eps,
        dbscan_min_samples=args.dbscan_min_samples,
        dbscan_max_points=args.dbscan_max_points,
        belt_line=args.belt_line,
        select_belt_line_interactive=args.select_belt_line,
        belt_band=args.belt_band,
        belt_angle=args.belt_angle,
        angle_threshold=args.angle_threshold,
        belt_angle_min_aspect=args.belt_angle_min_aspect,
        reject_upright=args.reject_upright,
        upright_ratio=args.upright_ratio,
        upright_min_height=args.upright_min_height,
        min_blob_width=args.min_blob_width,
        min_blob_height=args.min_blob_height,
        max_blob_width=args.max_blob_width,
        max_blob_height=args.max_blob_height,
        max_aspect=args.max_aspect,
        min_solidity=args.min_solidity,
        roi=args.roi,
        no_preview=args.no_preview,
        no_interactive=args.no_interactive,
        write_video=args.write_video,
        max_frames=args.max_frames,
    )
