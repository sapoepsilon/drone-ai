from huggingface_hub import hf_hub_download
from ultralytics import YOLO

models = [
    ("doguilmak/Drone-Detection-YOLOv11x", "weight/best.pt"),
    ("IRIS-Computer-Vision/YOLOv8s_EO_Drone_Detection", "weights-exp-0cb41bb1.pt"),
]
for repo_id, filename in models:
    try:
        p = hf_hub_download(repo_id=repo_id, filename=filename)
        m = YOLO(p)
        print(f"OK  {repo_id}  classes={m.names}  weights={p}")
    except Exception as e:
        print(f"ERR {repo_id}  {e!r}")
