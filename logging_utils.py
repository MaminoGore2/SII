import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List

LOG_PATH = Path("logs/history.json")
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

def append_record(
    source: str,
    original_filename: str,
    analysis_result: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
   
    counts = analysis_result.get("counts", {})
    total_detections = int(sum(counts.values())) if counts else 0

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "original_filename": original_filename,
        "total_detections": total_detections,
        "bicycle_count": int(analysis_result.get("bicycle_count", 0)),
        "occupancy_class": int(analysis_result.get("occupancy_class", 0)),
        "occupancy_label": analysis_result.get("occupancy_label", ""),
        "counts_by_class": counts,
        "processing_time_sec": round(
            float(analysis_result.get("processing_time", 0.0)), 3
        ),
        "image_width": int(analysis_result["image_size"][0]),
        "image_height": int(analysis_result["image_size"][1]),
        "model_name": model_name,
    }

    if LOG_PATH.exists():
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = []

    data.append(record)
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return record

def load_history() -> List[Dict[str, Any]]:

    if not LOG_PATH.exists():
        return []
    with open(LOG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)
