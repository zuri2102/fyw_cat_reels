
"""
STEP 3 — YOLO Cat Detection + OpenCV Visualizations + Heatmap
==============================================================
For each downloaded Short:
  1. Inspect only the first EARLY_FRAME_COUNT frames for a cat.
     If no cat found → skip video entirely.
  2. Among frames with a detection, pick the one with the SMALLEST
     bounding box (cat least zoomed-in / furthest from camera).
  3. Draw bounding box + center point + all measurements on the frame.
  4. Export annotated JPEG for visual verification.
  5. Merge detection data with metadata → cat_analysis.csv
  6. Generate a weighted heatmap showing where cat faces should be placed
     for maximum performance (weighted by like/view ratio).

Requirements:
    pip install ultralytics opencv-python pandas numpy scipy matplotlib

YOLO model:
    YOLOv8n (auto-downloaded ~6 MB on first run).
    Cat = COCO class 15. To use the HuggingFace fine-tuned cat model,
    download the .pt from https://huggingface.co/jake2004/Varun_cat-model2,
    set YOLO_MODEL to its path, and set CAT_CLASS_IDS = {0}.

Usage:
    python step3_detect_and_visualize.py
"""

import os
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# ── Configuration ──────────────────────────────────────────────────────────────
OUTPUT_DIR    = "../output4"
VIDEO_DIR = os.path.join(OUTPUT_DIR, "videos")
FRAMES_DIR    = os.path.join(OUTPUT_DIR, "frames")
VIZ_DIR       = os.path.join(OUTPUT_DIR, "visualizations")
METADATA_CSV  = os.path.join(OUTPUT_DIR, "shorts_metadata.csv")
MANIFEST_CSV  = os.path.join(OUTPUT_DIR, "download_manifest.csv")
ANALYSIS_CSV  = os.path.join(OUTPUT_DIR, "cat_analysis.csv")
HEATMAP_PATH  = os.path.join(OUTPUT_DIR, "placement_heatmap.png")

YOLO_MODEL        = "yolov8n.pt"
CAT_CLASS_IDS     = {15}       # COCO: 15 = cat
CONF_THRESH       = 0.35
EARLY_FRAME_COUNT = 30          # only inspect the first N frames; skip video if no cat found
MIN_BOX_AREA_PX   = 400        # ignore tiny false-positive boxes

# Face region: top portion of the cat bounding box
# (0.0 = top of box, 1.0 = bottom of box)
FACE_TOP_FRAC    = 0.0
FACE_BOTTOM_FRAC = 1.0

# Heatmap settings
HEATMAP_SIGMA    = 0.06        # Gaussian spread (~6% of frame)
HEATMAP_RES      = 100         # grid resolution
# ───────────────────────────────────────────────────────────────────────────────

os.makedirs(FRAMES_DIR, exist_ok=True)
os.makedirs(VIZ_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# Detection helpers
# ══════════════════════════════════════════════════════════════════════════════


import subprocess
import json

def get_video_dims(path):
    """Use ffprobe to get real dimensions because OpenCV is broken."""
    cmd = [
        'ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height', '-of', 'json', path
    ]
    result = subprocess.check_output(cmd)
    data = json.loads(result)
    return int(data['streams'][0]['width']), int(data['streams'][0]['height'])

def get_early_frames(video_path, max_frames=EARLY_FRAME_COUNT):
    abs_path = os.path.abspath(video_path)
    
    # 1. Get REAL dimensions from ffprobe
    try:
        width, height = get_video_dims(abs_path)
    except:
        width, height = 720, 1280 # Common Shorts fallback

    # 2. FFmpeg pipe
    command = [
        'ffmpeg', '-loglevel', 'quiet', '-i', abs_path,
        '-f', 'image2pipe', '-pix_fmt', 'bgr24',
        '-vcodec', 'rawvideo', '-frames:v', str(max_frames), '-'
    ]

    pipe = subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=10**8)
    frames = []
    idx = 0
    
    frame_size = width * height * 3
    while len(frames) < max_frames:
        raw_frame = pipe.stdout.read(frame_size)
        if len(raw_frame) != frame_size:
            break
            
        frame = np.frombuffer(raw_frame, dtype='uint8').reshape((height, width, 3))
        frames.append((idx, frame.copy()))
        idx += 1

    pipe.stdout.close()
    pipe.terminate()
    return frames

def detect_cats(model, frame):
    """Return list of cat detections as dicts."""
    results = model(frame, verbose=False)[0]
    cats = []
    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        if cls_id not in CAT_CLASS_IDS:
            continue
        conf = float(box.conf[0].item())
        if conf < CONF_THRESH:
            continue
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        area = (x2 - x1) * (y2 - y1)
        if area < MIN_BOX_AREA_PX:
            continue
        cats.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "conf": conf,
            "area_px": area,
            "cx": (x1 + x2) // 2,
            "cy": (y1 + y2) // 2,
        })
    return cats


def process_video(model, video_path, video_id):
    """
    Check only the first EARLY_FRAME_COUNT frames for a cat.
    If no cat is detected in those frames, return None (video is discarded).
    Among frames where a cat IS detected, pick the one with the smallest
    bounding box (cat furthest / least zoomed-in).
    """
    early_frames = get_early_frames(video_path)
    if not early_frames:
        return None

    h_frame, w_frame = early_frames[0][1].shape[:2]
    best = None

    for frame_idx, frame in early_frames:
        cats = detect_cats(model, frame)
        if not cats:
            continue
        dominant = max(cats, key=lambda c: c["area_px"])
        if best is None or dominant["area_px"] < best["box"]["area_px"]:
            best = {"frame_idx": frame_idx, "frame": frame,
                    "box": dominant, "all_cats": cats}

    if best is None:
        return None

    box = best["box"]
    frame_area = w_frame * h_frame

    face_y_top    = box["y1"] + int((box["y2"] - box["y1"]) * FACE_TOP_FRAC)
    face_y_bottom = box["y1"] + int((box["y2"] - box["y1"]) * FACE_BOTTOM_FRAC)
    face_cx = box["cx"]
    face_cy = (face_y_top + face_y_bottom) // 2

    return {
        "video_id":        video_id,
        "frame_idx":       best["frame_idx"],
        "frame_width":     w_frame,
        "frame_height":    h_frame,
        "box_x1":          box["x1"],
        "box_y1":          box["y1"],
        "box_x2":          box["x2"],
        "box_y2":          box["y2"],
        "box_area_px":     box["area_px"],
        "box_area_pct":    round(box["area_px"] / frame_area * 100, 4),
        "center_x":        box["cx"],
        "center_y":        box["cy"],
        "center_x_norm":   round(box["cx"] / w_frame, 4),
        "center_y_norm":   round(box["cy"] / h_frame, 4),
        "face_cx":         face_cx,
        "face_cy":         face_cy,
        "face_cx_norm":    round(face_cx / w_frame, 4),
        "face_cy_norm":    round(face_cy / h_frame, 4),
        "yolo_conf":       round(box["conf"], 4),
        "cats_in_frame":   len(best["all_cats"]),
        "_frame":          best["frame"],
    }


# ══════════════════════════════════════════════════════════════════════════════
# OpenCV visualization
# ══════════════════════════════════════════════════════════════════════════════

def draw_visualization(frame, result):
    """
    Draw on the frame:
      - Green bounding box around cat body
      - Green dot + (cx, cy) + normalized coords at body center
      - Orange dashed box around estimated face region
      - Orange dot + (face_cx, face_cy) + normalized coords at face center
      - Top-left info panel with measurements
    Returns annotated BGR image.
    """
    img = frame.copy()
    h, w = img.shape[:2]

    # Body bounding box (green)
    cv2.rectangle(img,
                  (result["box_x1"], result["box_y1"]),
                  (result["box_x2"], result["box_y2"]),
                  (30, 220, 30), 2)

    cx, cy = result["center_x"], result["center_y"]
    cv2.circle(img, (cx, cy), 7, (30, 220, 30), -1)
    cv2.circle(img, (cx, cy), 7, (255, 255, 255), 1)
    body_label = f"body ({cx}, {cy})  norm=({result['center_x_norm']:.3f}, {result['center_y_norm']:.3f})"
    _draw_label(img, body_label, cx, cy + 22, (30, 220, 30))

    # Face region box (orange dashed)
    face_y_top    = result["box_y1"] + int((result["box_y2"] - result["box_y1"]) * FACE_TOP_FRAC)
    face_y_bottom = result["box_y1"] + int((result["box_y2"] - result["box_y1"]) * FACE_BOTTOM_FRAC)
    _draw_dashed_rect(img,
                      (result["box_x1"], face_y_top),
                      (result["box_x2"], face_y_bottom),
                      (0, 165, 255), dash_length=8, thickness=2)

    fcx, fcy = result["face_cx"], result["face_cy"]
    cv2.circle(img, (fcx, fcy), 7, (0, 165, 255), -1)
    cv2.circle(img, (fcx, fcy), 7, (255, 255, 255), 1)
    face_label = f"face ({fcx}, {fcy})  norm=({result['face_cx_norm']:.3f}, {result['face_cy_norm']:.3f})"
    _draw_label(img, face_label, fcx, fcy - 14, (0, 165, 255))

    # Info panel
    lines = [
        f"video: {result['video_id']}",
        f"frame: {result['frame_idx']}",
        f"box area: {result['box_area_pct']:.2f}% of frame",
        f"box px: {result['box_area_px']:,}  ({result['box_x2']-result['box_x1']}x{result['box_y2']-result['box_y1']})",
        f"YOLO conf: {result['yolo_conf']:.3f}",
        f"cats in frame: {result['cats_in_frame']}",
        f"frame: {w}x{h}",
    ]
    _draw_panel(img, lines, x=10, y=10)

    return img


def _draw_label(img, text, x, y, color, scale=0.5, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = max(4, min(x - tw // 2, img.shape[1] - tw - 4))
    y = max(th + 4, min(y, img.shape[0] - 4))
    cv2.rectangle(img, (x - 2, y - th - 2), (x + tw + 2, y + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _draw_panel(img, lines, x, y, scale=0.45, pad=5):
    font = cv2.FONT_HERSHEY_SIMPLEX
    th = int(cv2.getTextSize("Ag", font, scale, 1)[0][1] * 1.6)
    panel_h = th * len(lines) + pad * 2
    panel_w = max(cv2.getTextSize(l, font, scale, 1)[0][0] for l in lines) + pad * 2
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + panel_w, y + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (x + pad, y + pad + th * (i + 1) - 4),
                    font, scale, (230, 230, 230), 1, cv2.LINE_AA)


def _draw_dashed_rect(img, pt1, pt2, color, dash_length=10, thickness=2):
    x1, y1 = pt1
    x2, y2 = pt2
    for (a, b) in [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                   ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]:
        _draw_dashed_line(img, a, b, color, dash_length, thickness)


def _draw_dashed_line(img, pt1, pt2, color, dash_length=10, thickness=2):
    x1, y1 = pt1
    x2, y2 = pt2
    length = ((x2 - x1)**2 + (y2 - y1)**2) ** 0.5
    if length == 0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    t = 0
    draw = True
    while t < length:
        t_end = min(t + dash_length, length)
        if draw:
            p1 = (int(x1 + dx * t),     int(y1 + dy * t))
            p2 = (int(x1 + dx * t_end), int(y1 + dy * t_end))
            cv2.line(img, p1, p2, color, thickness)
        t += dash_length
        draw = not draw


# ══════════════════════════════════════════════════════════════════════════════
# Heatmap
# ══════════════════════════════════════════════════════════════════════════════

def generate_heatmap(df_analysis, output_path):
    """
    Build a heatmap of optimal cat face placement weighted by like/view ratio.
    Each video contributes a 2D Gaussian centred on its face position,
    weighted by its like_view_ratio.
    """
    df = df_analysis.dropna(subset=["face_cx_norm", "face_cy_norm"]).copy()
    if df.empty:
        print("[!] No data to generate heatmap.")
        return

    df["weight"] = df["like_view_ratio"]
    df["weight"] /= df["weight"].sum()

    grid = np.zeros((HEATMAP_RES, HEATMAP_RES), dtype=np.float64)
    sigma_px = HEATMAP_SIGMA * HEATMAP_RES

    for _, row in df.iterrows():
        gx = int(np.clip(row["face_cx_norm"] * HEATMAP_RES, 0, HEATMAP_RES - 1))
        gy = int(np.clip(row["face_cy_norm"] * HEATMAP_RES, 0, HEATMAP_RES - 1))
        grid[gy, gx] += row["weight"]

    grid = gaussian_filter(grid, sigma=sigma_px)
    if grid.max() > 0:
        grid /= grid.max()

    fig, axes = plt.subplots(1, 2, figsize=(14, 7),
                             gridspec_kw={"width_ratios": [3, 1]})
    fig.patch.set_facecolor("#0d0d0d")

    ax = axes[0]
    ax.set_facecolor("#0d0d0d")

    im = ax.imshow(grid, origin="upper", cmap="inferno",
                   extent=[0, 1, 1, 0], aspect="auto",
                   alpha=0.92, interpolation="bicubic")

    # Rule-of-thirds overlay
    for v in [1/3, 2/3]:
        ax.axvline(v, color="white", alpha=0.18, linewidth=0.8, linestyle="--")
        ax.axhline(v, color="white", alpha=0.18, linewidth=0.8, linestyle="--")

    # Peak marker
    peak_gy, peak_gx = np.unravel_index(np.argmax(grid), grid.shape)
    peak_x = peak_gx / HEATMAP_RES
    peak_y = peak_gy / HEATMAP_RES
    ax.scatter([peak_x], [peak_y], s=180, facecolors="none",
               edgecolors="white", linewidths=1.5, zorder=5)
    ax.scatter([peak_x], [peak_y], s=30, color="white", zorder=6)
    ax.annotate(f"  peak ({peak_x:.2f}, {peak_y:.2f})",
                xy=(peak_x, peak_y), color="white", fontsize=9,
                xytext=(peak_x + 0.03, peak_y - 0.04))

    # Individual data points
    ax.scatter(df["face_cx_norm"], df["face_cy_norm"],
               c=df["weight"], cmap="cool", s=28, alpha=0.7,
               linewidths=0.4, edgecolors="white", zorder=4,
               label="individual videos")

    ax.set_title("Cat Face Placement Heatmap\n"
                 "(warmer = higher like/view ratio at that position)",
                 color="white", fontsize=13, pad=14)
    ax.set_xlabel("Horizontal position  (0 = left,  1 = right)",
                  color="#aaaaaa", fontsize=10)
    ax.set_ylabel("Vertical position  (0 = top,  1 = bottom)",
                  color="#aaaaaa", fontsize=10)
    ax.tick_params(colors="#888888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Relative performance weight", color="#aaaaaa", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#aaaaaa")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.3,
              labelcolor="white", facecolor="#222222")

    # Stats panel
    ax2 = axes[1]
    ax2.set_facecolor("#0d0d0d")
    ax2.axis("off")

    stats_lines = [
        f"n = {len(df)} videos",
        "",
        "── Body size ──",
        f"mean area: {df['box_area_pct'].mean():.2f}%",
        f"std area:  {df['box_area_pct'].std():.2f}%",
        f"min area:  {df['box_area_pct'].min():.2f}%",
        f"max area:  {df['box_area_pct'].max():.2f}%",
        "",
        "── Face placement ──",
        f"peak x:  {peak_x:.3f}",
        f"peak y:  {peak_y:.3f}",
        f"mean cx: {df['face_cx_norm'].mean():.3f}",
        f"mean cy: {df['face_cy_norm'].mean():.3f}",
        "",
        "── Performance ──",
        f"mean ratio: {df['like_view_ratio'].mean():.4f}",
        f"max ratio:  {df['like_view_ratio'].max():.4f}",
    ]

    for j, line in enumerate(stats_lines):
        ax2.text(0.05, 0.97 - j * 0.048, line,
                 transform=ax2.transAxes,
                 color="#cccccc" if line.startswith("──") else "#888888",
                 fontsize=9, verticalalignment="top",
                 fontfamily="monospace")

    plt.tight_layout(pad=2.0)
    plt.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"[✓] Heatmap saved: {output_path}")
    print(f"    Peak placement: x={peak_x:.3f} (0=left, 1=right), "
          f"y={peak_y:.3f} (0=top, 1=bottom)")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("[→] Loading YOLOv8 model…")
    model = YOLO(YOLO_MODEL)
    print(f"[✓] Model loaded. Cat class IDs: {CAT_CLASS_IDS}\n")

    df_meta     = pd.read_csv(METADATA_CSV)
    df_manifest = pd.read_csv(MANIFEST_CSV)
    ok_videos   = df_manifest[df_manifest["status"].isin(["ok", "skipped"])]
    print(f"[→] Processing {len(ok_videos)} videos…\n")

    detection_rows = []
    no_cat         = []

    for i, (_, mrow) in enumerate(ok_videos.iterrows(), 1):
        vid_id = mrow["video_id"]
        vpath  = os.path.join(VIDEO_DIR, f"{vid_id}.mp4")

        if not os.path.exists(str(vpath)):
            print(f"  [{i:>3}] {vid_id} — file missing")
            no_cat.append(vid_id)
            continue

        print(f"  [{i:>3}/{len(ok_videos)}] {vid_id} … ", end="", flush=True)
        try:
            result = process_video(model, str(vpath), vid_id)
        except Exception as e:
            print(f"✗ error: {e}")
            no_cat.append(vid_id)
            continue

        if result is None:
            print("✗ no cat in first frames — skipped")
            no_cat.append(vid_id)
            continue

        print(f"✓  area={result['box_area_pct']:.1f}%  "
              f"body=({result['center_x_norm']:.3f},{result['center_y_norm']:.3f})  "
              f"face=({result['face_cx_norm']:.3f},{result['face_cy_norm']:.3f})")

        frame = result.pop("_frame")
        viz   = draw_visualization(frame, result)
        viz_path = os.path.join(VIZ_DIR, f"{vid_id}_detection.jpg")
        cv2.imwrite(viz_path, viz)
        result["viz_path"] = viz_path
        detection_rows.append(result)

    if not detection_rows:
        print("\n[!] No cats detected in any video.")
        return

    df_detect = pd.DataFrame(detection_rows)
    df_final  = df_detect.merge(
        df_meta[["video_id", "url", "title", "uploader", "views",
                 "likes", "like_view_ratio", "upload_date"]],
        on="video_id", how="left"
    )

    col_order = [
        "video_id", "url", "title", "uploader", "upload_date",
        "views", "likes", "like_view_ratio",
        "box_area_pct", "box_area_px",
        "center_x_norm", "center_y_norm", "center_x", "center_y",
        "face_cx_norm",  "face_cy_norm",  "face_cx",  "face_cy",
        "box_x1", "box_y1", "box_x2", "box_y2",
        "frame_width", "frame_height", "frame_idx",
        "yolo_conf", "cats_in_frame", "viz_path",
    ]
    col_order = [c for c in col_order if c in df_final.columns]
    df_final  = df_final[col_order]
    df_final.to_csv(ANALYSIS_CSV, index=False)

    print(f"\n{'─'*65}")
    print(f"[✓] cat_analysis.csv  ({len(df_final)} rows) → {ANALYSIS_CSV}")
    print(f"[✓] OpenCV vis frames → {VIZ_DIR}/")
    print(f"    Skipped (no cat in first frames): {len(no_cat)} video(s)")
    print(f"{'─'*65}")

    print("\n[→] Generating placement heatmap…")
    generate_heatmap(df_final, HEATMAP_PATH)


if __name__ == "__main__":
    main()
