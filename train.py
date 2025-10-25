from ultralytics import YOLO
import os
import sys
from pathlib import Path

FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]  # YOLOv5 root directory
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))  # add ROOT to PATH
ROOT = Path(os.path.relpath(ROOT, Path.cwd())) 

if __name__ == '__main__':
    
    model=YOLO('/root/ultralytics-main/ultralytics/cfg/models/11/CBAM-WTConv-yolo11.yaml')
    #model.load('/root/ultralytics-main/yolo11n.pt')
    model.train(
        data='/root/ultralytics-main/mydata.yaml',
        imgsz=640,
        epochs=300,
        batch=16,
        close_mosaic=0,
        workers=4,
        optimizer='SGD',
        project='/root/ultralytics-main/runs/train',
        name='0121WtCS-yolo11',
    )