"""
Fine-tune YOLOv8 on a fire/smoke dataset.

1. Get a labeled dataset in YOLO format (Roboflow Universe has several
   free "fire smoke detection" datasets you can export directly in this
   format), or label your own with a tool like Roboflow / LabelImg / CVAT.

2. Your dataset folder should look like:

       fire_smoke_dataset/
         images/train/*.jpg
         images/val/*.jpg
         labels/train/*.txt
         labels/val/*.txt

3. Create fire_smoke.yaml (edit the paths to match your dataset):

       train: fire_smoke_dataset/images/train
       val:   fire_smoke_dataset/images/val
       names:
         0: fire
         1: smoke

4. Run this script:

       python train_yolo.py --data fire_smoke.yaml --epochs 100

The resulting best weights land in runs/detect/train/weights/best.pt --
pass that path to fire_smoke_yolo.py via --weights.

Dependencies: pip install ultralytics
"""

import argparse
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8 for fire/smoke detection")
    p.add_argument("--data", required=True, help="Path to dataset YAML (see docstring)")
    p.add_argument("--base-model", default="yolov8n.pt",
                    help="Starting checkpoint: yolov8n.pt (fastest) up to yolov8x.pt (most accurate)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()

    model = YOLO(args.base_model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    metrics = model.val()
    print(metrics)


if __name__ == "__main__":
    main()
