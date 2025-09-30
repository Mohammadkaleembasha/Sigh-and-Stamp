
from ultralytics import YOLO
from pdf2image import convert_from_path
import cv2
import os
import time
import torch

# Fix for PyTorch 2.6+ weights_only issue
original_torch_load = torch.load
torch.load = lambda *args, **kwargs: original_torch_load(*args, **{**kwargs, 'weights_only': False})

MODEL_PATH = r"B:\S&Sdetect\PREDEFINED_MODEL\best.pt"
_model_instance = None

def get_model():
    global _model_instance
    if _model_instance is None:
        _model_instance = YOLO(MODEL_PATH)
    return _model_instance

def run_detection(pdf_path, workdir="runs"):
    """
    Convert the given PDF to images, run YOLO detections per page, save annotated
    images, and return counts and paths.

    Returns: {
        'output_dir': str,
        'pages': [ {'index': int, 'image': str, 'annotated': str, 'counts': {label: int}} ],
        'total_counts': {label: int}
    }
    """
    os.makedirs(workdir, exist_ok=True)
    timestamp = int(time.time())
    output_dir = os.path.join(workdir, f"job_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    pages_dir = os.path.join(output_dir, "pages")
    ann_dir = os.path.join(output_dir, "annotated")
    os.makedirs(pages_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)

    start_time = time.time()

    pages = convert_from_path(pdf_path, dpi=200)

    page_entries = []
    total_counts = {}

    model = get_model()

    for i, page in enumerate(pages, start=1):
        img_path = os.path.join(pages_dir, f"page_{i}.jpg")
        page.save(img_path, "JPEG")

        results = model.predict(source=img_path, conf=0.25, verbose=False)
        result_img = results[0].plot()
        ann_path = os.path.join(ann_dir, f"page_{i}_annotated.jpg")
        cv2.imwrite(ann_path, result_img)

        labels = results[0].boxes.cls.cpu().numpy() if results[0].boxes is not None else []
        names = model.names
        page_count = {}
        for lbl in labels:
            name = names[int(lbl)]
            page_count[name] = page_count.get(name, 0) + 1
            total_counts[name] = total_counts.get(name, 0) + 1

        page_entries.append({
            'index': i,
            'image': img_path,
            'annotated': ann_path,
            'counts': page_count
        })

    end_time = time.time()
    duration = round(end_time - start_time, 2)

    return {
        'output_dir': output_dir,
        'pages': page_entries,
        'total_counts': total_counts,
        'seconds': duration
    }

if __name__ == "__main__":
    # CLI usage: python signatureandstamp.py path\to\file.pdf --workdir runs
    import argparse
    parser = argparse.ArgumentParser(description="Run signature/stamp detection on a PDF")
    parser.add_argument("pdf", help="Path to PDF file")
    parser.add_argument("--workdir", default="runs", help="Working directory for outputs")
    args = parser.parse_args()

    result = run_detection(args.pdf, workdir=args.workdir)
    print("\n===== Detection Summary =====")
    for page in result['pages']:
        print(f"Page {page['index']}: {page['counts']}")
    print("\nTotal counts across all pages:")
    print(result['total_counts'])
    print(f"\nOutputs saved under: {result['output_dir']} (in {result['seconds']}s)")
