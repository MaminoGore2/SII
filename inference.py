from ultralytics import YOLO
from PIL import Image
from typing import Dict, Any
import time
from pathlib import Path

DEFAULT_MODEL_PATH = Path("models/bicycle_yolov8n_seg.pt")


def classify_occupancy(bicycle_count: int):

    if bicycle_count == 0:
        return 0, "пусто"
    elif bicycle_count <= 2:
        return 1, "низкая"
    elif bicycle_count <= 5:
        return 2, "средняя"
    else:
        return 3, "высокая"


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> YOLO:

    if not model_path.exists():
        raise FileNotFoundError(
            f"Файл модели не найден: {model_path}. "
        )
    model = YOLO(str(model_path))
    return model


def analyze_image(image: Image.Image, model: YOLO, conf: float = 0.25) -> Dict[str, Any]:
    
    start_time = time.time()
    results = model.predict(image, imgsz=640, conf=conf)
    elapsed = time.time() - start_time

    result = results[0]

    # Аннотированное изображение (bbox + маски)
    annotated_bgr = result.plot()   # numpy (H, W, 3), BGR
    annotated_rgb = annotated_bgr[:, :, ::-1]  # BGR -> RGB
    annotated_image = Image.fromarray(annotated_rgb)

    boxes = result.boxes
    counts: Dict[str, int] = {}

    if boxes is not None and len(boxes) > 0:
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        for c in classes:
            class_name = model.names[int(c)]
            counts[class_name] = counts.get(class_name, 0) + 1

    bicycle_count = counts.get("bicycle", 0)
    occ_class, occ_label = classify_occupancy(bicycle_count)

    return {
        "annotated_image": annotated_image,
        "counts": counts,
        "bicycle_count": int(bicycle_count),
        "occupancy_class": int(occ_class),
        "occupancy_label": occ_label,
        "processing_time": float(elapsed),
        "image_size": image.size,  # (width, height)
    }
