import yt_dlp
import pandas as pd
import time
import os
import random

# ── Configuration ──────────────────────────────────────────────────────────────
SEARCH_QUERIES = [
    "cat life shorts", "tabby cat #shorts", "black cat shorts",
    "orange cat energy shorts", "maine coon shorts", "bengal cat shorts",
    "cat zoomies shorts", "dramatic cat shorts", "cat loaf shorts"
]
TARGET_COUNT     = 1300         
MIN_VIEWS        = 200      # Only accept videos with > 200 views
MAX_SKIP_PATIENCE = 15       # If 15 videos in a row are < 200 views, switch query
OUTPUT_DIR       = "../output5"
OUTPUT_CSV       = os.path.join(OUTPUT_DIR, "shorts_metadata.csv")
SLEEP_BETWEEN    = (0.5, 1.2)
# ───────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_video_ids_from_search(query, pool_size=500):
    """
    Dives past the first page by asking for a large playlistend.
    """
    # Force 'Popularity' sort (CAMSAhAD) to get high-view counts back
    search_url = f"https://www.youtube.com/results?search_query={query.replace(' ', '+')}&sp=CAMSAhAD"
    
    ydl_opts = {
        "quiet":        True,
        "no_warnings":  True,
        "extract_flat": True,
        "playlistend":  pool_size, # This forces it to scroll down multiple pages
    }
    
    valid_ids = []
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        print(f"    [Deep Search] Scrolling through results for '{query}'...")
        try:
            results = ydl.extract_info(search_url, download=False)
            for e in results.get("entries", []):
                if e and "id" in e:
                    valid_ids.append(e["id"])
        except Exception as e:
            print(f"    [!] Search error: {e}")
                
    return valid_ids

def get_video_metadata(video_id):
    url = f"https://www.youtube.com/shorts/{video_id}"
    ydl_opts = {"quiet": True, "no_warnings": True, "skip_download": True}
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
        
        views = info.get("view_count") or 0
        likes = info.get("like_count")
        if not likes or views == 0:
            return None, "stats hidden"

        return {
            "video_id": video_id,
            "url": url,
            "views": views,
            "likes": likes,
            "like_view_ratio": round(likes / views, 6),
            "title": info.get("title", ""),
            "uploader": info.get("uploader", ""),
            "subscribers": info.get("channel_follower_count"),
            "upload_date": info.get("upload_date", ""),
        }, None
    except Exception as e:
        return None, f"error: {str(e)[:20]}"

def main():
    seen_ids = set()
    rows = []

    # Resume capability
    if os.path.exists(OUTPUT_CSV):
        existing = pd.read_csv(OUTPUT_CSV)
        rows = existing.to_dict('records')
        seen_ids = set(existing['video_id'].tolist())
        print(f"[!] Resuming from {len(rows)} records.")

    for query in SEARCH_QUERIES:
        if len(rows) >= TARGET_COUNT: break
            
        print(f"\n[→] Starting Query: '{query}'")
        ids = get_video_ids_from_search(query)
        
        consecutive_low_views = 0
        
        for vid_id in ids:
            if len(rows) >= TARGET_COUNT: break
            if vid_id in seen_ids: continue
            seen_ids.add(vid_id)

            print(f"  [{len(rows)+1:>4}/{TARGET_COUNT}] {vid_id} … ", end="", flush=True)
            meta, skip_reason = get_video_metadata(vid_id)

            if meta is None:
                print(f"skipped ({skip_reason})")
                continue

            # Check View Threshold
            if meta['views'] < MIN_VIEWS:
                consecutive_low_views += 1
                print(f"skipped (Low Views: {meta['views']})")
                
                # Pivot check: If the "bottom of the barrel" is reached
                if consecutive_low_views >= MAX_SKIP_PATIENCE:
                    print(f"\n[!] Too many low-view videos in a row. Switching to next query...")
                    break 
                continue
            
            # If we find a good video, reset the patience counter
            consecutive_low_views = 0
            rows.append(meta)
            print(f"DONE (views={meta['views']:,})")

            time.sleep(random.uniform(*SLEEP_BETWEEN))
            
            if len(rows) % 25 == 0:
                pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)

    pd.DataFrame(rows).to_csv(OUTPUT_CSV, index=False)
    print(f"\n[✓] Finished! Total: {len(rows)}")

if __name__ == "__main__":
    main()
