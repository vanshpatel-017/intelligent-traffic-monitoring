import cv2
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from math import ceil
from ultralytics import YOLO

# ------------------------------------------------------------
# Paths and settings
# Paths are relative to the repository, so the project works after cloning.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CUSTOM_WEIGHTS = str(PROJECT_ROOT / "models" / "best.pt")
MOTORCYCLE_WEIGHTS = "yolov8s.pt"  # Ultralytics downloads this COCO checkpoint if needed.
INPUT_VIDEO = str(PROJECT_ROOT / "data" / "input_video.mp4")
OUTPUT_VIDEO = str(PROJECT_ROOT / "outputs" / "tracked_output.mp4")

DEVICE = 0                 # Use "cpu" if CUDA is unavailable.
CUSTOM_CONF = 0.15
MOTORCYCLE_CONF = 0.18
IOU_THRESHOLD = 0.50
USE_ROI = False            # Leave off initially to avoid filtering out motorcycles.

# A project ID is counted only after it has remained visible for this long.
MIN_VISIBLE_SECONDS = 1.2

# Require observations in at least this fraction of the confirmation window.
# This avoids counting a track that disappears for most of the confirmation window.
MIN_HIT_RATIO = 0.70

# Reconnect a new ByteTrack ID to a recent project ID for short gaps.
RECONNECT_MAX_AGE = 15

# ------------------------------------------------------------
# Class names, colors, and PCU weights
# ------------------------------------------------------------
def normalize_class(name):
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    aliases = {
        "2_wheeler": "two_wheeler",
        "twowheeler": "two_wheeler",
        "bike": "two_wheeler",
        "motorbike": "two_wheeler",
        "motorcycle": "two_wheeler",
        "scooter": "two_wheeler",
        "erickshaw": "e_rickshaw",
    }
    return aliases.get(key, key)


COLORS = {
    "two_wheeler": (0, 215, 255),
    "car": (0, 220, 0),
    "auto": (0, 255, 255),
    "e_rickshaw": (180, 105, 255),
    "bus": (255, 0, 255),
    "truck": (255, 128, 0),
    "ambulance": (0, 0, 255),
    "firetruck": (0, 69, 255),
    "police": (255, 0, 0),
    "jcb": (0, 140, 255),
}

PCU_WEIGHTS = {
    "car": 1.0,
    "two_wheeler": 0.5,
    "auto": 1.5,
    "bus": 3.0,
    "truck": 3.0,
    "ambulance": 2.0,
    "firetruck": 3.0,
    "jcb": 3.0,
    "e_rickshaw": 1.5,
    "police": 1.5,
}


def draw_count_box(frame, counts, total, pending):
    """Draw a compact count summary in the top-right corner."""
    h, w = frame.shape[:2]
    scale = max(0.45, min(0.65, w / 1600.0))
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, round(scale * 2))
    pad = 10

    lines = [f"Counted: {total}", f"Pending (<1.2 s): {pending}"]
    lines.extend(
        f"{name}: {count}"
        for name, count in sorted(counts.items())
        if count
    )
    lines = lines[:7]

    line_height = max(22, int(34 * scale / 0.6))
    text_width = max(
        cv2.getTextSize(line, font, scale, thickness)[0][0]
        for line in lines
    )

    box_width = min(w - 16, text_width + 2 * pad)
    box_height = line_height * len(lines) + 2 * pad
    x1 = w - box_width - 12
    y1 = 12
    x2 = x1 + box_width
    y2 = min(h - 8, y1 + box_height)

    shade = frame.copy()
    cv2.rectangle(shade, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.addWeighted(shade, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (230, 230, 230), 1)

    for i, line in enumerate(lines):
        y = y1 + pad + (i + 1) * line_height - 5
        cv2.putText(
            frame,
            line,
            (x1 + pad, y),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )


def box_iou(box_a, box_b):
    """Calculate intersection over union for two xyxy boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(1, ax2 - ax1) * max(1, ay2 - ay1)
    area_b = max(1, bx2 - bx1) * max(1, by2 - by1)
    return intersection / max(1, area_a + area_b - intersection)


def assign_vehicle_id(
    raw_id,
    box,
    class_name,
    frame_idx,
    raw_to_vehicle,
    vehicle_records,
    next_vehicle_id,
    used_ids_this_frame,
):
    """Map ByteTrack IDs to persistent project IDs, including brief class flips."""
    box = np.asarray(box, dtype=np.float32)

    if raw_id in raw_to_vehicle:
        vehicle_id = raw_to_vehicle[raw_id]
        vehicle_records[vehicle_id] = (box, class_name, frame_idx)
        used_ids_this_frame.add(vehicle_id)
        return vehicle_id, next_vehicle_id

    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    box_diagonal = np.hypot(x2 - x1, y2 - y1)

    best_vehicle_id = None
    best_distance = float("inf")

    for vehicle_id, (old_box, old_class, old_frame) in vehicle_records.items():
        age = frame_idx - old_frame
        if age < 1 or age > RECONNECT_MAX_AGE:
            continue
        if vehicle_id in used_ids_this_frame:
            continue

        ox1, oy1, ox2, oy2 = old_box
        old_center_x = (ox1 + ox2) / 2.0
        old_center_y = (oy1 + oy2) / 2.0
        distance = np.hypot(center_x - old_center_x, center_y - old_center_y)
        old_diagonal = np.hypot(ox2 - ox1, oy2 - oy1)
        distance_limit = max(35.0, 0.65 * max(box_diagonal, old_diagonal))
        overlap = box_iou(box, old_box)

        # Same-class tracks may reconnect by proximity. Different classes
        # require strong overlap so a class flip can reuse an ID without
        # merging two nearby but separate vehicles.
        if old_class == class_name:
            is_match = overlap >= 0.10 or distance <= distance_limit
        else:
            is_match = overlap >= 0.50

        if is_match and distance < best_distance:
            best_distance = distance
            best_vehicle_id = vehicle_id

    if best_vehicle_id is None:
        vehicle_id = next_vehicle_id
        next_vehicle_id += 1
    else:
        vehicle_id = best_vehicle_id

    raw_to_vehicle[raw_id] = vehicle_id
    vehicle_records[vehicle_id] = (box, class_name, frame_idx)
    used_ids_this_frame.add(vehicle_id)
    return vehicle_id, next_vehicle_id


# ------------------------------------------------------------
# Check paths and load both models
# ------------------------------------------------------------
for file_path in (CUSTOM_WEIGHTS, INPUT_VIDEO):
    if not Path(file_path).is_file():
        raise FileNotFoundError(f"File not found: {file_path}")
if not Path(MOTORCYCLE_WEIGHTS).is_file():
    print("The COCO motorcycle checkpoint will be downloaded by Ultralytics on first use.")

custom_model = YOLO(CUSTOM_WEIGHTS)
motorcycle_model = YOLO(MOTORCYCLE_WEIGHTS)

print("Custom model classes:", custom_model.names)
print("Motorcycle backup model:", MOTORCYCLE_WEIGHTS)

# ------------------------------------------------------------
# Read video properties and prepare output
# ------------------------------------------------------------
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    raise RuntimeError(f"Could not open input video: {INPUT_VIDEO}")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()

# Frames are timestamped at (index - 1) / FPS, so add two samples to make
# the condition strictly greater than the configured visibility threshold.
required_frames = max(1, int(np.floor(MIN_VISIBLE_SECONDS * fps)) + 2)
required_hits = max(1, int(ceil(required_frames * MIN_HIT_RATIO)))
print(
    f"Confirmation rule: {MIN_VISIBLE_SECONDS:.1f}s = {required_frames} frames; "
    f"at least {required_hits} observed frames are required."
)

output_path = Path(OUTPUT_VIDEO)
output_path.parent.mkdir(parents=True, exist_ok=True)
writer = cv2.VideoWriter(
    str(output_path),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height),
)
if not writer.isOpened():
    raise RuntimeError(f"Could not create output video: {OUTPUT_VIDEO}")

# Optional broad ROI, in normalized x,y coordinates.
roi_norm = np.array(
    [[0.05, 0.35], [0.95, 0.35], [0.99, 0.99], [0.01, 0.99]],
    dtype=np.float32,
)
roi = (roi_norm * np.array([width, height])).astype(np.int32)

# ByteTrack IDs map to persistent project IDs.
raw_to_vehicle = {}
vehicle_records = {}
vehicle_class_votes = defaultdict(Counter)
vehicle_first_seen = {}
vehicle_frame_hits = Counter()
confirmed_vehicle_ids = set()
next_vehicle_id = 1

# ------------------------------------------------------------
# Run both trackers on the same video
# ------------------------------------------------------------
try:
    custom_stream = custom_model.track(
        source=INPUT_VIDEO,
        tracker="bytetrack.yaml",
        conf=CUSTOM_CONF,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        persist=True,
        stream=True,
        verbose=False,
        imgsz=960,
    )

    # COCO class 3 is "motorcycle".
    motorcycle_stream = motorcycle_model.track(
        source=INPUT_VIDEO,
        tracker="bytetrack.yaml",
        classes=[3],
        conf=MOTORCYCLE_CONF,
        iou=IOU_THRESHOLD,
        device=DEVICE,
        persist=True,
        stream=True,
        verbose=False,
        imgsz=960,
    )

    for frame_idx, (custom_result, motorcycle_result) in enumerate(
        zip(custom_stream, motorcycle_stream),
        start=1,
    ):
        frame = custom_result.orig_img.copy()

        if USE_ROI:
            cv2.polylines(frame, [roi], True, (0, 220, 255), 2)

        # Detection tuple: (box, raw tracker ID, class name, confidence)
        detections = []
        custom_boxes = custom_result.boxes
        if custom_boxes is not None and custom_boxes.id is not None:
            for box, track_id, class_id, confidence in zip(
                custom_boxes.xyxy.cpu().numpy(),
                custom_boxes.id.int().cpu().numpy(),
                custom_boxes.cls.int().cpu().numpy(),
                custom_boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = box.astype(int)
                if USE_ROI:
                    foot_point = ((x1 + x2) / 2.0, float(y2))
                    if cv2.pointPolygonTest(roi, foot_point, False) < 0:
                        continue

                class_name = normalize_class(custom_model.names[int(class_id)])
                raw_id = ("custom", int(track_id))
                detections.append(
                    (box, raw_id, class_name, float(confidence))
                )

        # COCO motorcycle backup detections.
        motorcycle_boxes = motorcycle_result.boxes
        if motorcycle_boxes is not None and motorcycle_boxes.id is not None:
            custom_bike_boxes = [
                detection[0]
                for detection in detections
                if detection[2] == "two_wheeler"
            ]

            for box, track_id, confidence in zip(
                motorcycle_boxes.xyxy.cpu().numpy(),
                motorcycle_boxes.id.int().cpu().numpy(),
                motorcycle_boxes.conf.cpu().numpy(),
            ):
                x1, y1, x2, y2 = box.astype(int)
                if USE_ROI:
                    foot_point = ((x1 + x2) / 2.0, float(y2))
                    if cv2.pointPolygonTest(roi, foot_point, False) < 0:
                        continue

                # Skip backup boxes overlapping a custom two-wheeler box.
                overlaps_custom_bike = any(
                    box_iou(box, other_box) > 0.50
                    for other_box in custom_bike_boxes
                )

                if not overlaps_custom_bike:
                    raw_id = ("motorcycle_backup", int(track_id))
                    detections.append(
                        (box, raw_id, "two_wheeler", float(confidence))
                    )

        used_ids_this_frame = set()

        # Keep one class vote per project ID per frame (the strongest detection).
        frame_vehicle_observations = {}

        for box, raw_id, class_name, confidence in detections:
            vehicle_id, next_vehicle_id = assign_vehicle_id(
                raw_id=raw_id,
                box=box,
                class_name=class_name,
                frame_idx=frame_idx,
                raw_to_vehicle=raw_to_vehicle,
                vehicle_records=vehicle_records,
                next_vehicle_id=next_vehicle_id,
                used_ids_this_frame=used_ids_this_frame,
            )

            previous = frame_vehicle_observations.get(vehicle_id)
            if previous is None or confidence > previous[2]:
                frame_vehicle_observations[vehicle_id] = (
                    box,
                    class_name,
                    confidence,
                )

        # Apply one observation per project ID for this frame.
        for vehicle_id, (box, class_name, confidence) in frame_vehicle_observations.items():
            vehicle_first_seen.setdefault(vehicle_id, frame_idx)
            vehicle_frame_hits[vehicle_id] += 1
            vehicle_class_votes[vehicle_id][class_name] += confidence

            elapsed_frames = frame_idx - vehicle_first_seen[vehicle_id] + 1
            if (
                elapsed_frames >= required_frames
                and vehicle_frame_hits[vehicle_id] >= required_hits
            ):
                confirmed_vehicle_ids.add(vehicle_id)

            stable_name = vehicle_class_votes[vehicle_id].most_common(1)[0][0]
            color = COLORS.get(stable_name, (60, 220, 60))

            x1, y1, x2, y2 = box.astype(int)

            if vehicle_id in confirmed_vehicle_ids:
                label = f"ID {vehicle_id} {stable_name} {confidence:.2f}"
            else:
                label = f"ID {vehicle_id} PENDING {confidence:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            (text_w, text_h), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                2,
            )
            label_y = max(text_h + 6, y1)

            cv2.rectangle(
                frame,
                (x1, label_y - text_h - 6),
                (x1 + text_w + 6, label_y),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 3, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        # Only confirmed IDs contribute to the count and PCU summary.
        counts = Counter(
            vehicle_class_votes[vehicle_id].most_common(1)[0][0]
            for vehicle_id in confirmed_vehicle_ids
            if vehicle_class_votes[vehicle_id]
        )

        pending_count = sum(
            1
            for vehicle_id in vehicle_first_seen
            if vehicle_id not in confirmed_vehicle_ids
            and frame_idx - vehicle_records[vehicle_id][2] <= RECONNECT_MAX_AGE
        )

        draw_count_box(
            frame,
            counts,
            len(confirmed_vehicle_ids),
            pending_count,
        )
        writer.write(frame)

        if frame_idx % 60 == 0:
            print(
                f"Frame {frame_idx}/{frame_count} | "
                f"counted={len(confirmed_vehicle_ids)} | "
                f"pending={pending_count} | "
                f"two_wheeler={counts['two_wheeler']}"
            )

finally:
    writer.release()

# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------
final_counts = Counter(
    vehicle_class_votes[vehicle_id].most_common(1)[0][0]
    for vehicle_id in confirmed_vehicle_ids
    if vehicle_class_votes[vehicle_id]
)

total_pcu = sum(
    PCU_WEIGHTS.get(class_name, 1.0) * count
    for class_name, count in final_counts.items()
)

print(f"Done. Output saved to: {OUTPUT_VIDEO}")
print(
    f"Confirmed unique vehicles (visible > "
    f"{MIN_VISIBLE_SECONDS:.1f}s): {len(confirmed_vehicle_ids)}"
)
print(f"PCU traffic load: {total_pcu:.1f}")
print("Class counts:", dict(final_counts))
