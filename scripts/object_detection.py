# Copyright 2024-2026 NXP
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np
import os
from collections import Counter

import torch
import torchvision

# ---- Model / class config ----
IMG_SIZE = 512
CONF_THRES = 0.5
IOU_THRES = 0.45

# Exact order from model.names - do not reorder
CLASS_NAMES = ['A', 'B', 'C', 'Left', 'Right', 'Straight', 'X', 'Y', 'Z']

LETTER_CLASSES = {"a", "b", "c", "x", "y", "z"}
ARROW_CLASSES = {"left", "right", "straight"}
REQUIRED_LETTERS = {"A", "B", "C", "X", "Y", "Z"}  # exact casing as in CLASS_NAMES
TOP_CROP_FRACTION = 2 / 5  # keep only the top 2/5 of the frame height, full width


def letterbox(img, new_size=IMG_SIZE, color=(0, 0, 0)):
    """Resize preserving aspect ratio, pad with black (matches training preprocessing)."""
    h, w = img.shape[:2]
    scale = min(new_size / h, new_size / w)
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_h = new_size - new_h
    pad_w = new_size - new_w
    top, bottom = pad_h // 2, pad_h - pad_h // 2
    left, right = pad_w // 2, pad_w - pad_w // 2

    padded = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                 cv2.BORDER_CONSTANT, value=color)
    return padded, scale, left, top


def preprocess(frame, imgsz=IMG_SIZE):
    padded, scale, pad_left, pad_top = letterbox(frame, imgsz)
    img = padded[:, :, ::-1].transpose(2, 0, 1)  # BGR->RGB, HWC->CHW
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(img).unsqueeze(0)
    return tensor, scale, pad_left, pad_top


def cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes.unbind(1)
    x1 = cx - w / 2
    y1 = cy - h / 2
    x2 = cx + w / 2
    y2 = cy + h / 2
    return torch.stack([x1, y1, x2, y2], dim=1)


def scale_boxes(boxes, scale, pad_left, pad_top, orig_w, orig_h):
    boxes = boxes.clone()
    boxes[:, [0, 2]] -= pad_left
    boxes[:, [1, 3]] -= pad_top
    boxes /= scale
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, orig_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, orig_h)
    return boxes


def postprocess(pred, conf_thres=CONF_THRES, iou_thres=IOU_THRES):
    pred = pred[0]                # (4+num_classes, num_boxes)
    pred = pred.transpose(0, 1)   # (num_boxes, 4+num_classes)

    boxes_cxcywh = pred[:, :4]
    scores, classes = pred[:, 4:].max(1)

    mask = scores > conf_thres
    boxes_cxcywh = boxes_cxcywh[mask]
    scores = scores[mask]
    classes = classes[mask]

    if boxes_cxcywh.shape[0] == 0:
        return torch.zeros((0, 4)), torch.zeros((0,)), torch.zeros((0,), dtype=torch.long)

    boxes_xyxy = cxcywh_to_xyxy(boxes_cxcywh)
    keep = torchvision.ops.nms(boxes_xyxy, scores, iou_thres)
    return boxes_xyxy[keep], scores[keep], classes[keep]


def match_letters_to_arrows(boxes, scores, classes):
    """Pair each detected letter with the nearest (by x-center) unclaimed arrow.
    Returns (result_dict, letters_list, arrows_list) where letters_list/arrows_list
    also carry the box and confidence score for drawing/debugging."""
    letters = []
    arrows = []

    for box, score, cls in zip(boxes, scores, classes):
        name = CLASS_NAMES[int(cls)]
        name_lower = name.lower()
        x1, _, x2, _ = box.tolist()
        x_center = (x1 + x2) / 2
        if name_lower in LETTER_CLASSES:
            letters.append({"name": name, "x_center": x_center, "box": box, "conf": float(score)})
        elif name_lower in ARROW_CLASSES:
            arrows.append({"name": name, "x_center": x_center, "box": box, "conf": float(score)})

    result = {}
    used = set()
    for letter in letters:
        best_idx, best_dist = None, float("inf")
        for i, arrow in enumerate(arrows):
            if i in used:
                continue
            dist = abs(letter["x_center"] - arrow["x_center"])
            if dist < best_dist:
                best_dist, best_idx = dist, i
        if best_idx is not None:
            used.add(best_idx)
            result[letter["name"]] = arrows[best_idx]["name"]
        else:
            result[letter["name"]] = None

    return result, letters, arrows


def is_valid_detection(result_dict, letters):
    """True only if exactly one of each required letter (A,B,C,X,Y,Z) was detected,
    with no duplicates and no missing letters, and every letter has a matched arrow."""
    counts = Counter(l["name"] for l in letters)

    if set(counts.keys()) != REQUIRED_LETTERS:
        return False
    if any(count != 1 for count in counts.values()):
        return False
    if any(result_dict.get(letter) is None for letter in REQUIRED_LETTERS):
        return False
    return True


class ObjectRecognizer(Node):
    """
    ROS 2 Node that processes raw camera images to recognize traffic sign boards.
    It publishes the detected sign type/labels on the `/sign_board_detection` topic.
    """
    def __init__(self):
        super().__init__('object_recognizer')

        # Subscription for camera images.
        # NOTE: camera publishers typically use Best Effort reliability QoS.
        # Using the default (Reliable) here would silently receive zero messages.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            qos_profile_sensor_data)

        # Publisher for sign board detection results.
        self.publisher_sign = self.create_publisher(
            String,
            '/sign_board_detection',
            10)

        # Load the TorchScript model (exported from the trained YOLOv11n model).
        self.model = None
        try:
            dir_path = os.path.dirname(os.path.abspath(__file__))
            candidate_paths = [
                os.path.join(dir_path, 'best.torchscript'),
                os.path.join(dir_path, 'best.torchscript.zip'),
                os.path.join(dir_path, '..', 'best.torchscript'),
                os.path.join(dir_path, '..', 'best.torchscript.zip')
            ]
            model_path = next((p for p in candidate_paths if os.path.exists(p)), candidate_paths[0])
            if os.path.exists(model_path):
                self.model = torch.jit.load(model_path)
                self.model.eval()
                self.get_logger().info(f"Loaded TorchScript model from {model_path}")
            else:
                self.get_logger().warn(f"Model file not found at {candidate_paths[0]}")
        except Exception as e:
            self.get_logger().error(f"Failed to load TorchScript model: {e}")

        # Temporal consistency: only publish once the same result has been
        # detected on this many consecutive valid frames, to filter out
        # one-off misclassifications rather than guessing a confidence cutoff.
        self.required_consistent_frames = 5
        self.last_result = None
        self.consistent_count = 0

        self.get_logger().info("Object Recognizer Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to classify traffic signs."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        sign_detected = self.classify_sign(image)

        if sign_detected is not None:
            msg = String()
            msg.data = sign_detected
            self.publisher_sign.publish(msg)
            self.get_logger().info(f"Detected Sign Board: {sign_detected}")

    def classify_sign(self, image):
        """
        Crops the top portion of the frame (signs are consistently near the top,
        cropping out background reduces false positives), runs the TorchScript
        YOLOv11n model, applies NMS, and matches each letter to its nearest
        arrow (by x-center).

        Returns a flat "A=Left;B=Right;..." string ONLY if exactly one each of
        A,B,C,X,Y,Z was detected (no duplicates, none missing), every letter
        has a matched arrow, AND that same result has held for
        self.required_consistent_frames consecutive valid frames. Returns None
        otherwise (including when the model isn't loaded, the frame doesn't
        contain a full valid sign board, or the result hasn't stabilized yet).
        """
        if self.model is None:
            return None

        try:
            # Keep only the top TOP_CROP_FRACTION of the frame height, full width.
            orig_h_full, orig_w_full = image.shape[:2]
            crop_h = int(orig_h_full * TOP_CROP_FRACTION)
            cropped = image[0:crop_h, :, :]

            orig_h, orig_w = cropped.shape[:2]
            tensor, scale, pad_left, pad_top = preprocess(cropped)

            with torch.no_grad():
                pred = self.model(tensor)
                if isinstance(pred, (list, tuple)):
                    pred = pred[0]

            boxes, scores, classes = postprocess(pred)

            result_str = None
            if boxes.shape[0] > 0:
                boxes = scale_boxes(boxes, scale, pad_left, pad_top, orig_w, orig_h)
                result_dict, letters, arrows = match_letters_to_arrows(boxes, scores, classes)

                # Print confidence values for every detection in this frame.
                for item in letters + arrows:
                    print(f"[classify_sign] {item['name']}: conf={item['conf']:.2f}")

                if is_valid_detection(result_dict, letters):
                    # Sort alphabetically by letter (A first, Z last) rather than
                    # whatever order detections happened to come out in.
                    candidate = ";".join(f"{k}={v}" for k, v in sorted(result_dict.items()))

                    if candidate == self.last_result:
                        self.consistent_count += 1
                    else:
                        self.last_result = candidate
                        self.consistent_count = 1

                    if self.consistent_count >= self.required_consistent_frames:
                        result_str = candidate
                else:
                    # A frame that fails validation breaks the streak - don't let
                    # an occasional bad frame count toward, or hide behind, consistency.
                    self.last_result = None
                    self.consistent_count = 0

            return result_str

        except Exception as e:
            self.get_logger().error(f"Inference failed: {e}")
            return None


def main(args=None):
    rclpy.init(args=args)
    node = ObjectRecognizer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()