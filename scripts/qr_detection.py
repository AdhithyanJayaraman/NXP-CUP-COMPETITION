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
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
import cv2
import numpy as np


class QRDetector(Node):
    """
    ROS 2 Node that processes raw camera images to scan for QR codes.
    It publishes the detected QR code payload on the `/qr_detection` topic.

    Uses cv2.QRCodeDetector only (no external system libraries required,
    unlike pyzbar which depends on libzbar). Robustness against blur,
    uneven lighting, small/far codes, and skew is achieved through a
    layered set of preprocessing fallbacks instead of a second decoder.
    """
    def __init__(self):
        super().__init__('qr_detector')

        # Subscription for camera images.
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            10)

        # Publisher for QR code detection results.
        self.publisher_qr = self.create_publisher(
            String,
            '/qr_detection',
            10)

        # cv2 detector instance reused across frames (avoids re-alloc cost)
        self.qr_detector = cv2.QRCodeDetector()

        # Detect once whether this OpenCV build supports detectAndDecodeCurved
        # (helps with QR codes on a slightly warped/angled surface). Falls
        # back cleanly on older builds that don't have it.
        self._has_curved = hasattr(self.qr_detector, "detectAndDecodeCurved")

        self.get_logger().info("QR Detector Node started. Waiting for images...")

    def camera_image_callback(self, message):
        """Processes incoming camera frames to detect QR codes."""
        # Convert compressed image message to OpenCV format
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        qr_data = self.detect_qr_code(image)

        if qr_data is not None:
            # Publish the decoded QR payload
            msg = String()
            msg.data = qr_data
            self.publisher_qr.publish(msg)
            self.get_logger().info(f"Published QR Data: {qr_data}")

    def detect_qr_code(self, image):
        """
        Detect and decode a single QR code in the image using ROI cropping
        (top half) and a layered set of cv2-only fallback passes for
        robustness against motion blur, uneven lighting, small/far codes,
        and off-angle/warped codes:

          1. Plain cv2 detector on enhanced grayscale (fast path).
          2. Adaptive threshold (glare / uneven track lighting).
          3. Sharpened image (motion blur from vehicle movement).
          4. Upscaled image (small/far QR codes).
          5. detectAndDecodeCurved, if supported (angled/warped codes).

        Returns the decoded string, or None if no QR code is found.
        """
        try:
            # Get dynamic image dimensions (works for any resolution)
            height, width = image.shape[:2]
            # Crop to Region of Interest (ROI): Top half, full width
            roi = image[0:int(height / 2), 0:width]
            # Convert ROI to Grayscale
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

            # Enhance contrast to counter uneven track lighting
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)

            # --- Pass 1: plain cv2 detector (cheapest, fastest) ---
            data = self._try_decode(enhanced, "pass1_plain")
            if data is not None:
                return data

            # --- Pass 2: adaptive threshold (glare / shadows) ---
            thresh = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 11, 2)
            data = self._try_decode(thresh, "pass2_threshold")
            if data is not None:
                return data

            # --- Pass 3: sharpen (motion blur while car is moving) ---
            kernel = np.array([[0, -1, 0],
                                [-1, 5, -1],
                                [0, -1, 0]])
            sharp = cv2.filter2D(enhanced, -1, kernel)
            data = self._try_decode(sharp, "pass3_sharpen")
            if data is not None:
                return data

            # --- Pass 4: upscale (small/far QR codes) ---
            h, w = enhanced.shape
            upscaled = cv2.resize(enhanced, (w * 2, h * 2),
                                   interpolation=cv2.INTER_CUBIC)
            # area_scale=0.25 corrects for the 2x/2x (4x area) resize so
            # this prints the equivalent area in the original frame
            data = self._try_decode(upscaled, "pass4_upscale", area_scale=0.25)
            if data is not None:
                return data

            # --- Pass 5: curved detection (angled/warped codes), if available ---
            if self._has_curved:
                try:
                    data, points, _ = self.qr_detector.detectAndDecodeCurved(enhanced)
                    if data:
                        if points is not None:
                            pts = points.reshape(-1, 2)
                            area = cv2.contourArea(pts.astype(np.float32))
                            print(f"[pass5_curved] QR area: {area:.0f}")
                        return data
                except cv2.error:
                    pass

        except Exception as e:
            self.get_logger().debug(f"QR Detection failed: {e}")

        return None

    def _try_decode(self, gray, pass_name, area_scale=1.0):
        """
        Runs the cv2 detector on a grayscale image, returns data or None.

        area_scale corrects for passes that resize the image before
        detecting (e.g. the upscale pass), so all printed areas remain
        directly comparable regardless of which pass found the QR.
        """
        data, bbox, _ = self.qr_detector.detectAndDecode(gray)
        if bbox is not None and data != "":
            pts = bbox.reshape(-1, 2)
            area = cv2.contourArea(pts.astype(np.float32)) * area_scale
            print(f"[{pass_name}] QR area: {area:.0f}")
            return data
        return None


def main(args=None):
    rclpy.init(args=args)
    node = QRDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()