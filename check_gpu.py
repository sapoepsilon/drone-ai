import torch
print("torch", torch.__version__)
print("cuda runtime", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
print("device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  [{i}] {p.name}  {p.total_memory/1e9:.1f} GB")
from ultralytics import YOLO
print("ultralytics OK")
import transformers
print("transformers", transformers.__version__)
import supervision as sv
print("supervision", sv.__version__)
import cv2
print("opencv", cv2.__version__)
import av
print("pyav", av.__version__)
