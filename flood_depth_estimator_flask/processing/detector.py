from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_path='yolov8n.pt'):
        self.model = YOLO(model_path)

    def detect(self, image):
        res = self.model(image)[0]
        detections = []
        for i in range(len(res.boxes)):
            bbox = res.boxes.xyxy[i].cpu().numpy()
            cls = int(res.boxes.cls[i].cpu().numpy())
            conf = float(res.boxes.conf[i].cpu().numpy())
            mask = None
            if hasattr(res, 'masks') and res.masks is not None and len(res.masks.data) > i:
                mask = res.masks.data[i].cpu().numpy()
            detections.append({'bbox': bbox, 'class': cls, 'score': conf, 'mask': mask})
        return detections