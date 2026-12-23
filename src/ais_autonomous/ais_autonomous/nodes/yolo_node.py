"""(선택) YOLO 객체 인식: camera/image_raw -> detections.

ultralytics 패키지가 필요하다. pixi를 쓰면 `pixi run yolo`로 실행된다
"""
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .common import declare, msg_to_image, run


class Yolo(Node):
    def __init__(self):
        super().__init__('yolo')
        self.p = declare(self, model='yolov8n.pt', confidence=0.5)
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise SystemExit('ultralytics가 없습니다. pip install ultralytics 후 '
                             '다시 실행하세요.') from e
        self.model = YOLO(self.p['model'])
        self.create_subscription(Image, 'camera/image_raw', self.on_image,
                                 qos_profile_sensor_data)
        self.pub = self.create_publisher(Detection2DArray, 'detections', 5)

    def on_image(self, msg):
        result = self.model(msg_to_image(msg), conf=self.p['confidence'], verbose=False)[0]
        out = Detection2DArray(header=msg.header)
        for box in result.boxes:
            cx, cy, w, h = (float(v) for v in box.xywh[0])
            d = Detection2D(header=msg.header)
            d.bbox.center.position.x, d.bbox.center.position.y = cx, cy
            d.bbox.size_x, d.bbox.size_y = w, h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = result.names[int(box.cls[0])]
            hyp.hypothesis.score = float(box.conf[0])
            d.results.append(hyp)
            out.detections.append(d)
        self.pub.publish(out)


def main():
    run(Yolo)


if __name__ == '__main__':
    main()
