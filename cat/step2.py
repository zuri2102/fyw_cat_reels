import yt_dlp
import pandas as pd
import os
import time
import random

# ── Configuration ──────────────────────────────────────────────────────────────
OUTPUT_DIR   = "../output4"
METADATA_CSV = os.path.join(OUTPUT_DIR, "shorts_metadata.csv")
VIDEO_DIR    = os.path.join(OUTPUT_DIR, "videos")
MANIFEST_CSV = os.path.join(OUTPUT_DIR, "download_manifest.csv")
SLEEP_BETWEEN = (2, 5) # Hotspot IPs rotate, but don't go too fast
# ───────────────────────────────────────────────────────────────────────────────

os.makedirs(VIDEO_DIR, exist_ok=True)

def download_video(video_id, dest_path):
    url = f"https://www.youtube.com/shorts/{video_id}"
    
    ydl_opts = {
        "quiet":       True,
        "no_warnings": True,
        # Force H.264 to stay safe for OpenCV
        "format":      "bestvideo[vcodec^=avc1][height<=720]+bestaudio[ext=m4a]/best[ext=mp4][height<=720]/best",
        "outtmpl":     dest_path,
        "merge_output_format": "mp4",
        
        # --- REPLACING IMPERSONATE WITH MANUAL STEALTH ---
        "user_agent": "Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Mobile Safari/537.36",
        "referer": "https://www.google.com/",
        "add_header": [
            "Accept-Language: en-US,en;q=0.9",
            "Accept: text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8"
        ],
        # Forces yt-dlp to use a specific client signature that often bypasses bot checks
        "extractor_args": {
            "youtube": {
                "player_client": ["android", "ios"],
                "skip": ["dash", "hls"]
            }
        },
        # ------------------------------------------------
        
        "retries": 10,
        "fragment_retries": 10,
    }
    
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    return os.path.exists(dest_path)

def main():
    if not os.path.exists(METADATA_CSV):
        print(f"Error: Could not find {METADATA_CSV}")
        return

    df = pd.read_csv(METADATA_CSV)
    print(f"[→] {len(df)} videos in metadata. Downloading to {VIDEO_DIR}/\n")

    manifest = []

    for i, row in df.iterrows():
        vid_id    = row["video_id"]
        dest_path = os.path.join(VIDEO_DIR, f"{vid_id}.mp4")
        idx_str   = f"[{i+1:>4}/{len(df)}]" # Padded for 4 digits (1400)

        if os.path.exists(dest_path):
            print(f"  {idx_str} {vid_id} — already exists")
            manifest.append({"video_id": vid_id, "status": "skipped", "path": dest_path})
            continue

        print(f"  {idx_str} {vid_id} — downloading…", end="", flush=True)
        try:
            ok = download_video(vid_id, dest_path)
            if ok:
                size_mb = os.path.getsize(dest_path) / 1e6
                print(f"  ✓  ({size_mb:.1f} MB)")
                manifest.append({"video_id": vid_id, "status": "ok", "path": dest_path})
            else:
                print("  ✗ error: file missing")
                manifest.append({"video_id": vid_id, "status": "error: missing", "path": ""})
        except Exception as e:
            error_msg = str(e).split('\n')[0] # Keep log tidy
            print(f"  ✗ {error_msg}")
            manifest.append({"video_id": vid_id, "status": f"error: {error_msg}", "path": ""})

        # Randomized sleep to break up request patterns
        time.sleep(random.uniform(*SLEEP_BETWEEN))

    # Save manifest periodically or at end
    pd.DataFrame(manifest).to_csv(MANIFEST_CSV, index=False)
    ok_count = sum(1 for m in manifest if m["status"] in ("ok", "skipped"))
    print(f"\n[✓] {ok_count}/{len(df)} videos ready. Manifest saved.")

if __name__ == "__main__":
    main()