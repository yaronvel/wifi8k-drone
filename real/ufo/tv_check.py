"""Is the TV in the picture, and where/how big? (Ori: "if you don't recognize the TV, don't take off" and "make
sure we don't get closer to it"). YOLOv8n (COCO class 62 = tv) on the upright camera frame.
"""
import os
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))


class TVCheck:
    def __init__(self, conf=0.25):
        self.model = YOLO(os.path.join(HERE, "yolov8n.pt"))
        self.conf = conf

    def check(self, frame):
        """-> (seen, confidence, centre (x, y) or None, box (x, y, w, h) or None)."""
        r = self.model.predict(frame, imgsz=320, conf=self.conf, classes=[62], verbose=False)[0]
        if not len(r.boxes):
            return False, 0.0, None, None
        i = int(r.boxes.conf.argmax())
        x1, y1, x2, y2 = (float(v) for v in r.boxes.xyxy[i])
        return True, float(r.boxes.conf[i]), ((x1 + x2) / 2, (y1 + y2) / 2), (x1, y1, x2 - x1, y2 - y1)


if __name__ == "__main__":
    import sys, cv2
    tc = TVCheck()
    for p in sys.argv[1:]:
        s, c, cen, box = tc.check(cv2.imread(p))
        print(p.split("/")[-1], s, round(c, 2), None if box is None else tuple(round(v) for v in box))
