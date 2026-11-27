# Copyright 2024-2026 NXP
# Copyright 2016 Open Source Robotics Foundation, Inc.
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
import numpy as np
import cv2
import math
from collections import deque
from synapse_msgs.msg import EdgeVectors
from std_msgs.msg import String, Bool, Float32
from sensor_msgs.msg import LaserScan


QOS_PROFILE_DEFAULT = 10

RED_COLOR = (0, 0, 255)
BLUE_COLOR = (255, 0, 0)
GREEN_COLOR = (0, 255, 0)
YELLOW_COLOR = (0, 255, 255)  # used to draw buffered/fallback vectors

# Lowered magnitude to allow shorter contours during sharp turns
VECTOR_MAGNITUDE_MINIMUM = 8.0 

# --- New tunables ---
VECTOR_BUFFER_LEN = 0          # how many past frames of vectors to remember
PERP_COS_THRESHOLD = 0.30      # |cos(angle)| below this ~= perpendicular (~80-100deg)
PERP_PROXIMITY_RATIO = 0.40     # how close midpoints must be (relative to vector length) to count as "same area"


class EdgeVectorsPublisher(Node):
    """
    ROS 2 Node that processes raw camera images using fixed-perspective
    Inverse Perspective Mapping (IPM) and Adaptive Thresholding.
    """
    def __init__(self):
        super().__init__('edge_vectors_publisher')

        # Subscriptions
        self.subscription_camera = self.create_subscription(
            CompressedImage,
            '/camera/image_raw/compressed',
            self.camera_image_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_qr = self.create_subscription(
            String,
            '/qr_detection',
            self.qr_detection_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_lidar = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            QOS_PROFILE_DEFAULT)

        # Publishers
        self.publisher_edge_vectors = self.create_publisher(
            EdgeVectors,
            '/edge_vectors',
            QOS_PROFILE_DEFAULT)

        self.publisher_thresh_image = self.create_publisher(
            CompressedImage,
            "/debug_images/thresh_image",
            QOS_PROFILE_DEFAULT)

        self.publisher_vector_image = self.create_publisher(
            CompressedImage,
            "/debug_images/vector_image",
            QOS_PROFILE_DEFAULT)

        self.publisher_hospital_var = self.create_publisher(
            Bool,
            '/hospital_var',
            QOS_PROFILE_DEFAULT)
            
        self.publisher_pixel_val = self.create_publisher(
            Float32,
            '/pixel_val',
            QOS_PROFILE_DEFAULT)
        
        self.image_height = 0
        self.image_width = 0

        # Hospital Mode State Variables
        self.hospital_mode = False
        self.building_seen_by_lidar = False

        # Rolling buffer of last known-good vector sets (list of [vector_left, vector_right, ...])
        self.vector_buffer = deque(maxlen=VECTOR_BUFFER_LEN)

    def publish_debug_image(self, publisher, image):
        """Helper function to publish OpenCV debug images to ROS topics."""
        message = CompressedImage()
        _, encoded_data = cv2.imencode('.jpg', image)
        message.format = "jpeg"
        message.data = encoded_data.tobytes()
        publisher.publish(message)

    # def qr_detection_callback(self, message):
    #     """
    #     Receives QR codes scanned from the buildings.
    #     If it matches our current target destination, start approaching until wall check triggers.
    #     """
    #     self.get_logger().info(f"Heard QR code: {message.data}")
    #     print(self.current_destination)

    #     if message.data == f"{{LOC: {self.current_destination}}}" :
    #         self.get_logger().info(f"Target Destination Matched ({message.data})! Beginning approach for side wall check.")
    #         self.approaching_target = True



    def extract_best_vector_from_mask(self, mask, rover_point, debug_img):
        """
        Processes a half-image mask (left or right) to extract the best vector.
        This guarantees left and right sides don't interfere with each other.
        """
        h, w = mask.shape[:2]
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]

        best_vector = None
        min_distance = float('inf')

        for contour in contours:
            coordinates = contour[:, 0, :]

            # Include points higher up the frame (h * 0.25) to catch sharp turns
            near_coords = coordinates[coordinates[:, 1] > (h * 0.25)]

            if len(near_coords) < 10:
                continue

            min_y_value = np.min(near_coords[:, 1])
            max_y_value = np.max(near_coords[:, 1])

            min_y_coords = near_coords[near_coords[:, 1] == min_y_value]
            max_y_coords = near_coords[near_coords[:, 1] == max_y_value]

            min_y_coord = min_y_coords[0]
            max_y_coord = max_y_coords[0]

            magnitude = np.linalg.norm(min_y_coord - max_y_coord)
            if magnitude > VECTOR_MAGNITUDE_MINIMUM:
                [vx, vy, x0, y0] = cv2.fitLine(near_coords, cv2.DIST_L2, 0, 0.01, 0.01)

                y_bot = float(max_y_value)
                y_top = float(min_y_value)

                x_bot = float(x0 + (y_bot - y0) * (vx / (vy + 1e-6)))
                x_top = float(x0 + (y_top - y0) * (vx / (vy + 1e-6)))

                pt_top = [max(0.0, min(float(w), x_top)), y_top]
                pt_bot = [max(0.0, min(float(w), x_bot)), y_bot]

                middle_point = np.array([(pt_top[0] + pt_bot[0]) / 2.0, (pt_top[1] + pt_bot[1]) / 2.0])
                distance = np.linalg.norm(middle_point - rover_point)

                # Draw all candidate vectors in blue
                cv2.line(debug_img, (int(pt_top[0]), int(pt_top[1])), (int(pt_bot[0]), int(pt_bot[1])), BLUE_COLOR, 1)

                if distance < min_distance:
                    min_distance = distance
                    best_vector = [pt_top, pt_bot]

        return best_vector

    def vectors_conflict(self, v1, v2):
        """
        Returns True if v1 and v2 are near-perpendicular to each other AND
        sit close together spatially (i.e. likely the same noisy edge/corner
        getting picked up twice rather than two real lane boundaries).
        """
        d1 = np.array(v1[1]) - np.array(v1[0])
        d2 = np.array(v2[1]) - np.array(v2[0])
        n1 = np.linalg.norm(d1)
        n2 = np.linalg.norm(d2)
        if n1 < 1e-3 or n2 < 1e-3:
            return False

        cos_angle = abs(np.dot(d1, d2) / (n1 * n2))
        is_perpendicular = cos_angle < PERP_COS_THRESHOLD

        mid1 = (np.array(v1[0]) + np.array(v1[1])) / 2.0
        mid2 = (np.array(v2[0]) + np.array(v2[1])) / 2.0
        proximity_thresh = ((n1 + n2) / 2.0) * PERP_PROXIMITY_RATIO
        is_close = np.linalg.norm(mid1 - mid2) < proximity_thresh

        return is_perpendicular and is_close

    def compute_vectors_from_image(self, image, thresh):
        """
        Warps full images to BEV, masks left/right halves, and extracts vectors independently.
        """
        h, w = thresh.shape[:2]

        # FIXED FULL-FRAME PERSPECTIVE WARP
        src = np.float32([
            [w * 0.25, h * 0.50],
            [w * 0.75, h * 0.50],
            [w * 0.95, h * 1.00],
            [w * 0.05, h * 1.00]
        ])

        dst = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])

        M = cv2.getPerspectiveTransform(src, dst)

        thresh_warped = cv2.warpPerspective(thresh, M, (w, h), flags=cv2.INTER_NEAREST)
        image_warped = cv2.warpPerspective(image, M, (w, h))

        rover_point = np.array([w / 2.0, h])
        half_w = int(w / 2.0)

        # STRICT LEFT/RIGHT MASKING: Guarantees right side processes independently
        mask_left = np.zeros_like(thresh_warped)
        mask_right = np.zeros_like(thresh_warped)

        mask_left[:, :half_w] = thresh_warped[:, :half_w]
        mask_right[:, half_w:] = thresh_warped[:, half_w:]

        # Extract best vector from each side separately
        vector_left = self.extract_best_vector_from_mask(mask_left, rover_point, image_warped)
        vector_right = self.extract_best_vector_from_mask(mask_right, rover_point, image_warped)

        # Reject near-perpendicular, spatially-overlapping pairs (keep the longer one)
        if vector_left is not None and vector_right is not None:
            if self.vectors_conflict(vector_left, vector_right):
                len_l = np.linalg.norm(np.array(vector_left[0]) - np.array(vector_left[1]))
                len_r = np.linalg.norm(np.array(vector_right[0]) - np.array(vector_right[1]))
                if len_l >= len_r:
                    vector_right = None
                else:
                    vector_left = None

        final_vectors = []

        if vector_left is not None:
            pt_top = (int(vector_left[0][0]), int(vector_left[0][1]))
            pt_bot = (int(vector_left[1][0]), int(vector_left[1][1]))
            cv2.line(image_warped, pt_top, pt_bot, GREEN_COLOR, 3)
            final_vectors.append(vector_left)

        if vector_right is not None:
            pt_top = (int(vector_right[0][0]), int(vector_right[0][1]))
            pt_bot = (int(vector_right[1][0]), int(vector_right[1][1]))
            cv2.line(image_warped, pt_top, pt_bot, GREEN_COLOR, 3)
            final_vectors.append(vector_right)

        # --- Buffer fallback: reuse last known vectors when nothing detected this frame ---
        if len(final_vectors) == 0 and len(self.vector_buffer) > 0:
            final_vectors = self.vector_buffer[-1]
            for v in final_vectors:
                pt_top = (int(v[0][0]), int(v[0][1]))
                pt_bot = (int(v[1][0]), int(v[1][1]))
                cv2.line(image_warped, pt_top, pt_bot, YELLOW_COLOR, 3)  # yellow = fallback vector
        elif len(final_vectors) > 0:
            self.vector_buffer.append(final_vectors)

        return final_vectors, image_warped, thresh_warped

    def process_image_for_edge_vectors(self, image):
        """
        Preprocesses camera frame with Adaptive Thresholding to stop flickering.
        """
        self.image_height, self.image_width, _ = image.shape
        h, w = self.image_height, self.image_width

        # --- Colored Obstacle Eraser ---
        # Convert to HSV to find highly saturated (colorful) objects
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Create a mask where Saturation is greater than 30 (much stricter)
        # This brutally erases brown, blue, red, etc.
        _, color_mask = cv2.threshold(hsv[:,:,1], 30, 255, cv2.THRESH_BINARY)

        # 1. Convert to Grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Mathematically "erase" the colored obstacles by forcing them to pure white
        # This prevents the shadow logic and Otsu threshold from detecting them as black edges
        gray[color_mask == 255] = 255

        # 2. Adaptive Otsu Thresholding + Blur (Fixes flickering lines)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Compute warp matrix to get the mean of the debug image area only
        src = np.float32([[w * 0.25, h * 0.50], [w * 0.75, h * 0.50], [w * 0.95, h * 1.00], [w * 0.05, h * 1.00]])
        dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        M = cv2.getPerspectiveTransform(src, dst)
        blurred_warped = cv2.warpPerspective(blurred, M, (w, h))

        otsu_thresh_val, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # --- GRAY OBSTACLE ERASER ---
        # If the true black line is missing, Otsu will hallucinate by picking the next darkest
        # thing (like a gray obstacle) and calling it black. We hard-cap the threshold to prevent this!
        otsu_thresh_val = min(otsu_thresh_val, 95)
        _, thresh = cv2.threshold(blurred, otsu_thresh_val, 255, cv2.THRESH_BINARY_INV)
        
        # Check if the debug image is in shadow (darker overall)
        avg_pixel_value = np.mean(blurred_warped)
        is_shadow = avg_pixel_value < 180
        
        if self.hospital_mode:
            # Make black detection very strict during Hospital Mode
            stricter_thresh_val = max(5, otsu_thresh_val - 65.0)
            _, thresh = cv2.threshold(blurred, stricter_thresh_val, 255, cv2.THRESH_BINARY_INV)
        elif is_shadow:
            # Make black detection stricter in shadow mode
            stricter_thresh_val = max(5, otsu_thresh_val - 60.0)
            _, thresh = cv2.threshold(blurred, stricter_thresh_val, 255, cv2.THRESH_BINARY_INV)

        # 3. Compute independent side vectors
        final_vectors, debug_img, thresh_warped = self.compute_vectors_from_image(image, thresh)

        # Add text indication to the debug image
        mode_text = "HOSPITAL MODE" if self.hospital_mode else ("SHADOW MODE" if is_shadow else "NORMAL MODE")
        text = f"Avg Pixel: {avg_pixel_value:.1f} | Mode: {mode_text}"
        color = (0, 0, 255) if (self.hospital_mode or is_shadow) else (0, 255, 0)
        cv2.putText(debug_img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        if self.hospital_mode:
            # Prominent visual indicator banner on debug image during Hospital Mode
            cv2.putText(debug_img, "[HOSPITAL MODE ACTIVE]", (int(w * 0.15), 65), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 3)

        # Publish debug frames
        self.publish_debug_image(self.publisher_thresh_image, thresh_warped)
        self.publish_debug_image(self.publisher_vector_image, debug_img)

        pixel_msg = Float32()
        pixel_msg.data = float(avg_pixel_value)
        self.publisher_pixel_val.publish(pixel_msg)

        return final_vectors

    def qr_detection_callback(self, message):
        """Triggers Hospital Mode when a Hospital QR code is detected."""
        self.get_logger().info(f"Heard QR code: {message.data}")
        if "HOSPITAL" in message.data:
            self.hospital_mode = True
            self.building_seen_by_lidar = False
            self.get_logger().info("HOSPITAL MODE ACTIVATED via QR Code! Strict thresholding ON.")

    def lidar_callback(self, message):
        """Monitors LIDAR scan to handle Hospital Mode deactivation sequence."""
        if not self.hospital_mode:
            return

        num_readings = len(message.ranges)
        if num_readings == 0:
            return

        right_section = message.ranges[int(num_readings * 0.10):int(num_readings * 0.25)]
        left_section = message.ranges[int(num_readings * 0.70):int(num_readings * 0.80)]

        right_occupied = len(right_section) > 0 and all(not math.isinf(r) and not math.isnan(r) and r < 8.0 for r in right_section)
        left_occupied = len(left_section) > 0 and all(not math.isinf(r) and not math.isnan(r) and r < 8.0 for r in left_section)

        building_currently_present = right_occupied or left_occupied

        # Step 1: Register that an obstacle/building has appeared on at least one side
        if building_currently_present:
            if not self.building_seen_by_lidar:
                self.building_seen_by_lidar = True
                self.get_logger().info("Hospital Mode: Obstacle/Building detected by LIDAR on at least one side!")

        # Step 2: Only after building was seen, when BOTH sides become obstacle-free, turn OFF Hospital Mode!
        elif self.building_seen_by_lidar and not building_currently_present:
            self.hospital_mode = False
            self.building_seen_by_lidar = False
            self.get_logger().info("Hospital Mode DEACTIVATED: Both sides of LIDAR are now obstacle-free!")

    def camera_image_callback(self, message):
        """Processes incoming camera frames and publishes detected EdgeVectors."""
        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        vectors = self.process_image_for_edge_vectors(image)

        vectors_message = EdgeVectors()
        vectors_message.image_height = self.image_height
        vectors_message.image_width = self.image_width
        vectors_message.vector_count = 0

        # Populate ROS message dynamically based on 0, 1, or 2 vectors found
        if len(vectors) > 0:
            vectors_message.vector_1[0].x = float(vectors[0][0][0])
            vectors_message.vector_1[0].y = float(vectors[0][0][1])
            vectors_message.vector_1[1].x = float(vectors[0][1][0])
            vectors_message.vector_1[1].y = float(vectors[0][1][1])
            vectors_message.vector_count += 1

        if len(vectors) > 1:
            vectors_message.vector_2[0].x = float(vectors[1][0][0])
            vectors_message.vector_2[0].y = float(vectors[1][0][1])
            vectors_message.vector_2[1].x = float(vectors[1][1][0])
            vectors_message.vector_2[1].y = float(vectors[1][1][1])
            vectors_message.vector_count += 1

        self.publisher_edge_vectors.publish(vectors_message)

        # Continuously publish Hospital Mode status to /hospital_var
        hosp_msg = Bool()
        hosp_msg.data = self.hospital_mode
        self.publisher_hospital_var.publish(hosp_msg)


def main(args=None):
    rclpy.init(args=args)
    node = EdgeVectorsPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()