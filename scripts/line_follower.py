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

from concurrent import futures
import rclpy
from rclpy.node import Node
import math
import time
from sensor_msgs.msg import Joy, LaserScan, CompressedImage
from std_msgs.msg import String, Bool, Float32
from synapse_msgs.msg import EdgeVectors, ServerCommunication
from nav_msgs.msg import Odometry
import cv2
import numpy as np

QOS_PROFILE_DEFAULT = 10
PI = math.pi

# Control bounds
SPEED_MIN = 0.0
SPEED_MAX = 1.0
TURN_MIN = -1.0
TURN_MAX = 1.0
a=4
b=0

class LineFollower(Node):
    """
    Core controller Node for the B3RB buggy working with Bird's-Eye View (IPM) vectors.
    """
    def __init__(self):
        super().__init__('line_follower')

        # ------------------ Subscriptions ------------------
        self.subscription_vectors = self.create_subscription(
            EdgeVectors,
            '/edge_vectors',
            self.edge_vectors_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_lidar = self.create_subscription(
            LaserScan,
            '/scan',
            self.lidar_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_server = self.create_subscription(
            ServerCommunication,
            '/ServerCommunication',
            self.server_communication_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_qr = self.create_subscription(
            String,
            '/qr_detection',
            self.qr_detection_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_signs = self.create_subscription(
            String,
            '/sign_board_detection',
            self.sign_board_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_debug_img = self.create_subscription(
            CompressedImage,
            '/debug_images/vector_image',
            self.debug_image_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_odom = self.create_subscription(
            Odometry,
            '/cerebri/out/odometry',
            self.odom_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_hospital_var = self.create_subscription(
            Bool,
            '/hospital_var',
            self.hospital_var_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_pixel_val = self.create_subscription(
            Float32,
            '/pixel_val',
            self.pixel_val_callback,
            QOS_PROFILE_DEFAULT)

        self.subscription_odom = self.create_subscription(
            Odometry,
            '/cerebri/out/odometry',
            self.odometry_callback,
            QOS_PROFILE_DEFAULT)

        # ------------------ Publishers ------------------
        self.publisher_joy = self.create_publisher(
            Joy,
            '/cerebri/in/joy',
            QOS_PROFILE_DEFAULT)

        self.publisher_server = self.create_publisher(
            ServerCommunication,
            '/ServerCommunication',
            QOS_PROFILE_DEFAULT)

        self.publisher_target_img = self.create_publisher(
            CompressedImage,
            '/debug_images/target_center',
            QOS_PROFILE_DEFAULT)

        # ------------------ State Variables & Timer ------------------
        self.target_speed = 0.15
        self.target_turn = 0.0

        self.obstacle_in_front = False
        self.patient_id = None
        self.hospital_id = None
        self.current_destination = "A"  # Default starting destination
        self.mission_completed = False

        # State variables for QR and LIDAR approach sequence
        self.approaching_target = False
        self.ack_msg_sent = False
        self.reached_msg_sent = False
        self._message_counter = 0
        self.halted = False
    
        self.is_waiting = False
        self.wait_start_time = 0.0
        self.cross_junction = False
        self.avoidance_offset = 0.0
        self.current_target_x = None
        self.current_yaw = 0.0
        self.reference_yaw = None
        self.pending_mode = None
        self.last_line_side = None
        self.lane_heading_yaw = None
        self.line_loss_start_time = None
        self.pending_signboard_count = 0
        self.turn_signboard_count = 0
        self.hospital_var = False
        self.avg_pixel_value = 0.0
        self.hospital_mission_completed = False
        self.parking_side = 0 
        self.last_wall_time = time.time()
        self.last_sim_time = self.get_clock().now().nanoseconds / 1e9
        self.current_rtf = 1.0
        self.ack_msg_recieved = False

        self.started_parking_manuver = False
        self.parked = False
        self.rotating_90 = False
        self.rotation_done = False
    
       # updated every odometry message
        self.current_yaw_2 = 0.0
        self.yaw_at_park = None      # yaw snapshot at the moment obstacle was detected
        self.started_parking_manuver = False
        self.fully_parked = False

        # Timer to publish drive commands at 10Hz
        self.control_timer = self.create_timer(0.1, self.publish_drive_commands)

        self.get_logger().info("Line Follower controller initialized in IPM Mode.")

    #functions required for parking
    @staticmethod
    def quaternion_to_yaw(qz, qw):
        # Valid when qx = qy = 0 (planar rotation only, which is the case here)
        return 2.0 * math.atan2(qz, qw)
    @staticmethod
    def normalize_angle(angle):
        # Wrap angle to [-pi, pi] so rotation-amount math doesn't break at the +-180 boundary
        while angle > math.pi:
            angle -= 2.0 * math.pi
        while angle < -math.pi:
            angle += 2.0 * math.pi
        return angle

    def _is_valid(self, r, range_max):
        return not math.isinf(r) and not math.isnan(r) and r < range_max

    def check_if_parked(self, message):
        """
        Splits the full 360-element LIDAR scan into 4 quadrants (front, right,
        back, left - 90 degrees each) and checks if the minimum distance in
        EVERY quadrant is under 0.3m. If so, we're boxed in on all sides -
        i.e. parked. Stops the buggy and returns True/False.
        """
        range_max = message.range_max

        front_sector = message.ranges[135:225]
        right_sector = message.ranges[45:135]
        left_sector = message.ranges[225:315]
        back_sector = list(message.ranges[315:360]) + list(message.ranges[0:45])

        quadrants = {
            "front": front_sector,
            "right": right_sector,
            "left": left_sector,
            "back": back_sector,
        }

        for name, sector in quadrants.items():
            valid = [r for r in sector if self._is_valid(r, range_max)]
            if not valid or min(valid) >= 0.6:
                return False  # this quadrant is not close to an obstacle - not boxed in yet

        # All 4 quadrants have something within 0.6m -> parked
        self.get_logger().info("Parked - inside parking zone on all sides.")
        self.target_speed = 0.0
        self.target_turn = 0.0
        self.fully_parked = True
        return True

    def odometry_callback(self, message):
        q = message.pose.pose.orientation
        self.current_yaw_2 = self.quaternion_to_yaw(q.z, q.w)

        if self.rotating_90 and not self.rotation_done:
            yaw_diff = self.normalize_angle(self.current_yaw_2 - self.yaw_at_park)

            if abs(yaw_diff) >= math.radians(90.0):
                self.get_logger().info("Completed 90 degree turn - stopping.")
                self.target_speed = 0.0
                self.target_turn = 0.0
                self.rotating_90 = False
                self.rotation_done = True
                
    def publish_drive_commands(self):
        """Timer callback publishing current speed and turn to Cerebri."""
        current_wall_time = time.time()
        current_sim_time = self.get_clock().now().nanoseconds / 1e9
        delta_wall = current_wall_time - self.last_wall_time
        delta_sim = current_sim_time - self.last_sim_time
        
        if delta_wall > 0.001:
            inst_rtf = delta_sim / delta_wall
            self.current_rtf = 0.9 * getattr(self, 'current_rtf', 1.0) + 0.1 * inst_rtf
            
        self.last_wall_time = current_wall_time
        self.last_sim_time = current_sim_time

        msg = Joy()
        msg.buttons = [1, 0, 0, 0, 0, 0, 0, 1]  # Manual override button configuration
        msg.axes = [0.0, self.target_speed, 0.0, self.target_turn]
        self.publisher_joy.publish(msg)

    def rover_move_manual_mode(self, speed, turn):
        """Sets target speed and turn values within physical bounds."""
        self.target_speed = float(max(min(speed, SPEED_MAX), -SPEED_MAX))
        self.target_turn = float(max(min(turn, TURN_MAX), -TURN_MAX))

    # ------------------ Callback Implementations ------------------

    def edge_vectors_callback(self, message):
        """
        Receives top-down IPM lane vectors and calculates proportional steering.
        """
        global a
        width = float(message.image_width)
        height = float(message.image_height)
       
        buggy_x = width / 2.0  

        # Control Parameters - Dynamic Speed Scaling based on RTF
        calculated_speed = 0.4 * getattr(self, 'current_rtf', 1.0)
        base_speed = max(0.15, min(0.4, calculated_speed))  # Up to 0.5 proportionally
        crawl_speed = 0.25    # Low speed required for Ackermann steering search
        spin_speed = 0.20     # Steering angle during search
        KP = 0.01       # Proportional gain

        is_searching = False
        target_center_x = buggy_x

        # Calculate vector X coordinate near wheel level in top-down IPM space
        def get_ipm_x_bottom(v):
            p_top = v[0]
            p_bot = v[1]

            dy = float(p_bot.y - p_top.y)
            dx = float(p_bot.x - p_top.x)

            if abs(dy) < 1.0:
                return float(p_bot.x)

            # Extrapolate to wheel bumper level (Y = height) in IPM space
            x_bot = float(p_bot.x) + (height - float(p_bot.y)) * (dx / dy)
            return max(0.0, min(width, x_bot))

        if message.vector_count == 2:
            # -------------------------------------------------------------
            # CASE 1: Both Boundaries Visible
            # -------------------------------------------------------------
            x1 = get_ipm_x_bottom(message.vector_1)
            x2 = get_ipm_x_bottom(message.vector_2)

            left_x = min(x1, x2)
            right_x = max(x1, x2)

            self.last_known_half_width = max((right_x - left_x) / 2.0, width * 0.18)
            fixed_offset = width * 0.15

            if a == 1:
                # Turn Left: Hug the left line
                target_center_x = left_x + fixed_offset
            elif a == 2:
                # Turn Right: Hug the right line
                target_center_x = right_x - fixed_offset
            else:
                # a == 3 (Straight) or a == 4 (Default): Follow middle
                target_center_x = (left_x + right_x) / 2.0

            self.last_line_side = "CENTER"
            self.lane_heading_yaw = getattr(self, 'current_yaw', 0.0)
            self.line_loss_start_time = None

        elif message.vector_count == 1:
            # -------------------------------------------------------------
            # CASE 2: Single Boundary Visible
            # -------------------------------------------------------------
            x1 = get_ipm_x_bottom(message.vector_1)
            half_lane = getattr(self, 'last_known_half_width', width * 0.18)
            fixed_offset = width * 0.15

            # Line Straddle Override Trigger: Line is directly under the vehicle (on the line)
            if abs(x1 - buggy_x) < (width * 0.12):
                target_center_x = self.perform_line_recovery(x1, buggy_x, width)
            else:
                if a == 1: # Turning Left
                    if x1 < buggy_x:
                        target_center_x = x1 + fixed_offset # Hug left line
                    else:
                        target_center_x = x1 - half_lane - fixed_offset
                elif a == 2: # Turning Right
                    if x1 > buggy_x:
                        target_center_x = x1 - fixed_offset # Hug right line
                    else:
                        target_center_x = x1 + half_lane + fixed_offset
                else:
                    # Default / Straight
                    if x1 < buggy_x:
                        target_center_x = x1 + half_lane + fixed_offset
                    else:
                        target_center_x = x1 - half_lane - fixed_offset


        else:
            # -------------------------------------------------------------
            # CASE 3: No Lines Visible
            # -------------------------------------------------------------
            is_searching = True
            target_center_x = buggy_x
            
            # Trigger the pending turn now that we are in the junction AND passed a signboard AND hospital_var is False
            if getattr(self, 'pending_mode', None) is not None and getattr(self, 'pending_signboard_count', 0) >= 1 and not getattr(self, 'hospital_var', False):
                a = self.pending_mode
                self.get_logger().info(f"Junction + Signboard confirmed (0 vectors) & Hospital Mode OFF. Triggering Mode a={a}")
                self.pending_mode = None
                self.pending_signboard_count = 0

            if a in [1, 2, 3]:
                self.cross_junction = True
                self.turn_signboard_count = 0  # Reset signboard counter for turn/straight completion
    
        self.current_target_x = target_center_x
    

        # Raw vision target before obstacle offset
        raw_vision_target = target_center_x
        vision_steer = (raw_vision_target - buggy_x) * KP

        # OBSTACLE AVOIDANCE IMPLEMENTATION FOR MOVEMENT 
        obs_shift = 0.0
        if getattr(self, 'avoidance_offset', 0.0) != 0.0:
            # Use boosted cap (1.60 max steer) after RECOVERY, normal cap (1.30) otherwise
            is_boosted = getattr(self, 'post_recovery_boost', False)
            max_steer_cap = 1.60 if is_boosted else 1.30
            obs_mult = 0.50 if is_boosted else 0.40625
            obs_shift_raw = width * obs_mult * self.avoidance_offset
            max_shift = max_steer_cap / KP  # Convert max steer cap to max pixel shift
            obs_shift = max(-max_shift, min(max_shift, obs_shift_raw))
            target_center_x += obs_shift
            target_center_x = max(0.0, min(width, target_center_x))


        obstacle_steer = obs_shift * KP
        border_steer = getattr(self, 'last_border_steer', 0.0)

        avoidance_severity = abs(getattr(self, 'avoidance_offset', 0.0))
        if avoidance_severity > 0.0:
            base_speed = crawl_speed  # Match turning crawl speed (0.15 m/s) during obstacle avoidance
        
        if getattr(self, 'avoidance_state', 'CLEAR') == 'RECOVERY':
            error = target_center_x - buggy_x
            self.recovery_vision_turn = -(error * KP)  # Flip sign: rear wheels lead when reversing
            return


        # -----------------------------------------------------------------
        # Drive Command Execution
        # -----------------------------------------------------------------
        if self.halted:
            # Buggy is stopped (e.g. at a building)
            self.rover_move_manual_mode(speed=0.0, turn=0.0)
        elif is_searching:
            if a==1:
                self.rover_move_manual_mode(speed=crawl_speed, turn=spin_speed)  #Turn Left 
            elif a==2:
                self.rover_move_manual_mode(speed=crawl_speed, turn=-spin_speed)  #Turn Right
            elif a==3:
                self.rover_move_manual_mode(speed=crawl_speed, turn=0.0)  #Go Straight Slowly
            else:
                self.rover_move_manual_mode(speed=base_speed, turn=0.0) 
    
        else:
            self.current_target_x = target_center_x
            error = target_center_x - buggy_x
            turn_command = error * KP
            self.rover_move_manual_mode(speed=base_speed, turn=turn_command)

            if getattr(self, 'avoidance_offset', 0.0) != 0.0 or abs(border_steer) > 0.0:
                self.get_logger().info(
                    f"[STEER BREAKDOWN] VisionSteer: {vision_steer:+.3f} | BorderSteer: {border_steer:+.3f} | ObstacleSteer: {obstacle_steer:+.3f} | NetSteer: {turn_command:+.3f} | Speed: {base_speed:.2f}m/s"
                )

    def lidar_callback(self, message):
        """
        Receives LIDAR range measurements.a=
        If we are currently approaching our target building, stop as soon as either
        the left or right side reading is not infinite (detects building/wall).
        """
        global a
        num_readings = len(message.ranges)
        if num_readings == 0:
            return

        # -------------------------------------------------------------
        # 1. OBSTACLE AVOIDANCE & JUNCTION RESET
        # -------------------------------------------------------------
        # Front is at 0.50 (180 degrees) due to backwards LIDAR (Spins CCW)
        front_left_sector = message.ranges[int(num_readings * 0.30):int(num_readings * 0.50)]
        front_right_sector = message.ranges[int(num_readings * 0.50):int(num_readings * 0.70)]
    
        # Side sectors for detecting signboards / buildings
        right_sector = message.ranges[int(num_readings * 0.15):int(num_readings * 0.35)]
        left_sector  = message.ranges[int(num_readings * 0.65):int(num_readings * 0.85)]

        def get_min_dist(sector):
            valid = [r for r in sector if not math.isinf(r) and not math.isnan(r) and r > 0.1]
            return min(valid) if valid else float('inf')

        min_right = get_min_dist(front_right_sector)
        min_left = get_min_dist(front_left_sector)

        # MODIFY HERE TILL DOWN LINE 367 ( DONT MODIFY ANYTHING ELSE )
        current_time = self.get_clock().now().nanoseconds / 1e9

        if a == 4:
            obs_front_distances = []
            obs_left_distances  = []
            obs_right_distances = []

            left_blocked_rays   = 0
            right_blocked_rays  = 0
            total_corridor_rays = 0

            FRONT_LOOKAHEAD_MAX = 1.20   # 1.20m lookahead distance
            OBSTACLE_THRESH     = 1.20   # 1.20m obstacle threshold
            EMERGENCY_THRESH    = 0.25
            CLEAR_THRESH        = 1.40   # 1.40m path clearance distance

            for i, r in enumerate(message.ranges):
                if math.isnan(r) or r < 0.05:
                    continue
                angle = message.angle_min + i * message.angle_increment
                angle = math.atan2(math.sin(angle), math.cos(angle))

                x_fwd = r * math.cos(angle)
                y_lat = r * math.sin(angle)

                # Standard Expanding Trapezoid (Fan/Spotlight): 0.18m half-width at bumper (0.10m), expanding to 0.60m half-width at 1.20m
                corridor_half_w = 0.18 + (x_fwd / FRONT_LOOKAHEAD_MAX) * (0.60 - 0.18)

                if x_fwd > 0.10 and x_fwd <= FRONT_LOOKAHEAD_MAX:
                    if abs(y_lat) <= corridor_half_w:
                        total_corridor_rays += 1
                        if not math.isinf(r) and r <= OBSTACLE_THRESH:
                            obs_front_distances.append(r)
                            if y_lat > 0:
                                left_blocked_rays += 1
                                obs_left_distances.append(r)
                            else:
                                right_blocked_rays += 1
                                obs_right_distances.append(r)
                    elif y_lat > corridor_half_w and y_lat <= 0.80:
                        if not math.isinf(r) and r <= 1.20:
                            obs_left_distances.append(r)
                    elif y_lat < -corridor_half_w and y_lat >= -0.80:
                        if not math.isinf(r) and r <= 1.20:
                            obs_right_distances.append(r)

            obs_min_front = min(obs_front_distances) if obs_front_distances else 10.0
            obs_min_left  = min(obs_left_distances)  if obs_left_distances  else 10.0
            obs_min_right = min(obs_right_distances) if obs_right_distances else 10.0

            OBSTACLE_DETECT_MIN = 2
            CLEAR_DETECT_MIN    = 4

            avoidance_state = getattr(self, 'avoidance_state', 'CLEAR')
            avoidance_start_time = getattr(self, 'avoidance_start_time', 0.0)

            # Determine swerve direction (Obstacle on RIGHT -> Swerve LEFT (+1.0), Obstacle on LEFT -> Swerve RIGHT (-1.0))
            if right_blocked_rays > left_blocked_rays:
                chosen_dir = 1.0   # Obstacle on RIGHT -> Swerve LEFT (+1.0)
            elif left_blocked_rays > right_blocked_rays:
                chosen_dir = -1.0  # Obstacle on LEFT -> Swerve RIGHT (-1.0)
            else:
                chosen_dir = 1.0 if obs_min_right < obs_min_left else -1.0

            total_blocked = left_blocked_rays + right_blocked_rays
            blocked_ratio = total_blocked / max(1, total_corridor_rays)

            # Emergency Brake State (RECOVERY)
            if obs_min_front < EMERGENCY_THRESH and avoidance_state != 'RECOVERY':
                self.rover_move_manual_mode(speed=0.0, turn=0.0)
                self.avoidance_state = 'RECOVERY'
                self.avoidance_start_time = current_time
                self.avoidance_dir = chosen_dir
                self.get_logger().error(f"[RAY AVOIDANCE] EMERGENCY STOP! Obstacle at {obs_min_front:.2f}m. Entering RECOVERY.")
            elif avoidance_state == 'CLEAR':
                self.clear_detect_count = 0
                if obs_min_front < OBSTACLE_THRESH:
                    self.obstacle_detect_count = getattr(self, 'obstacle_detect_count', 0) + 1
                else:
                    self.obstacle_detect_count = max(0, getattr(self, 'obstacle_detect_count', 0) - 1)

                if getattr(self, 'obstacle_detect_count', 0) >= OBSTACLE_DETECT_MIN:
                    self.obstacle_detect_count = 0
                    self.avoidance_dir = chosen_dir
                    self.avoidance_state = 'SWERVING'
                    self.avoidance_start_time = current_time
                    swerving_push = max(0.30, min(1.0, blocked_ratio * 1.2))
                    self.avoidance_offset = self.avoidance_dir * swerving_push
                    direction_str = "LEFT" if self.avoidance_dir > 0 else "RIGHT"
                    self.get_logger().warn(
                        f"[RAY AVOIDANCE] Obstacle at {obs_min_front:.2f}m! Swerving {direction_str} | LeftBlocked: {left_blocked_rays} | RightBlocked: {right_blocked_rays} | TotalRays: {total_corridor_rays} | BlockedRatio: {blocked_ratio:.2f} | Push: {self.avoidance_offset:+.2f}"
                    )
            elif avoidance_state == 'SWERVING':
                elapsed = current_time - avoidance_start_time
                if obs_min_front < OBSTACLE_THRESH:
                    swerving_push = max(0.30, min(1.0, blocked_ratio * 1.2))
                    self.avoidance_offset = getattr(self, 'avoidance_dir', 1.0) * swerving_push

                direction_str = "LEFT" if getattr(self, 'avoidance_dir', 1.0) > 0 else "RIGHT"
                self.get_logger().info(
                    f"[RAY AVOIDANCE] Dir: {direction_str} | Dist: {obs_min_front:.2f}m | LeftBlocked: {left_blocked_rays} | RightBlocked: {right_blocked_rays} | TotalRays: {total_corridor_rays} | BlockedRatio: {blocked_ratio:.2f} | SwervePush: {self.avoidance_offset:+.2f}"
                )

                if obs_min_front > OBSTACLE_THRESH + 0.2 or elapsed > 3.0:
                    self.avoidance_state = 'PASSING'
                    self.avoidance_start_time = current_time
                    self.avoidance_offset = getattr(self, 'avoidance_dir', 1.0) * 0.4
                    self.get_logger().info("[RAY AVOIDANCE] Obstacle clearing — transitioning to PASSING.")

            elif avoidance_state == 'PASSING':
                elapsed = current_time - avoidance_start_time
                if obs_min_front < OBSTACLE_THRESH:
                    self.avoidance_dir = chosen_dir
                    self.avoidance_state = 'SWERVING'
                    self.avoidance_start_time = current_time
                    swerving_push = max(0.30, min(1.0, blocked_ratio * 1.2))
                    self.avoidance_offset = self.avoidance_dir * swerving_push
                    self.get_logger().warn("[RAY AVOIDANCE] Subsequent obstacle! Re-swerving.")
                else:
                    decay_factor = max(0.0, 1.0 - elapsed / 1.5)
                    self.avoidance_offset = getattr(self, 'avoidance_dir', 1.0) * 0.3 * decay_factor
                    if obs_min_front > CLEAR_THRESH and elapsed > 1.0:
                        self.clear_detect_count = getattr(self, 'clear_detect_count', 0) + 1
                    else:
                        self.clear_detect_count = 0
                    if getattr(self, 'clear_detect_count', 0) >= CLEAR_DETECT_MIN:
                        self.clear_detect_count = 0
                        self.avoidance_state = 'CLEAR'
                        self.avoidance_offset = 0.0
                        self.get_logger().info("[RAY AVOIDANCE] Path clear. Resuming normal line following.")

            elif avoidance_state == 'RECOVERY':
                elapsed = current_time - avoidance_start_time
                recovery_turn = getattr(self, 'avoidance_dir', 1.0) * 0.7
                self.rover_move_manual_mode(speed=-0.12, turn=recovery_turn)
                self.get_logger().warn(
                    f"[RECOVERY REVERSE] Reversing | Elapsed: {elapsed:.1f}s / 6.0s | Clearance: {obs_min_front:.2f}m | RevTurn: {recovery_turn:+.3f}"
                )
                
                if (obs_min_front > 2.00 and elapsed > 2.0) or elapsed > 6.0:
                    self.avoidance_state = 'PASSING'
                    self.avoidance_start_time = current_time
                    self.avoidance_offset = getattr(self, 'avoidance_dir', 1.0) * 0.4
                    self.obstacle_detect_count = 0
                    self.recovery_vision_turn = 0.0  # Reset stale reverse steer
                    self.post_recovery_boost = True   # Enable 1.60 max steer boost after recovery
                    self.get_logger().info("[RAY AVOIDANCE] RECOVERY complete — entering PASSING with boosted steer (1.60 max).")
        else:
            self.avoidance_state = 'CLEAR'
            self.avoidance_offset = 0.0
            self.avoidance_dir = 0.0

        # TILL HERE ITS FOR OBSTACLE AVOIDANCE 

        # Reset straight mode (a=3) to default mode (a=4) using LIDAR side detections

        # Signboard detection - always running (not gated by a==3)
        sign_threshold = 1.2
        min_left_side = get_min_dist(left_sector)
        min_right_side = get_min_dist(right_sector)

        if min_right_side < sign_threshold and min_left_side < sign_threshold:
            if not getattr(self, 'in_signboard_range', False):
                self.in_signboard_range = True

                # Track signboard crossing for pending junction turn
                if getattr(self, 'pending_mode', None) is not None:
                    self.pending_signboard_count = getattr(self, 'pending_signboard_count', 0) + 1
                    self.get_logger().info(f"Signboard crossed for pending turn. Count = {self.pending_signboard_count}")

                # Track signboard crossing during active turns (a=1, 2)
                if a in [1, 2]:
                    self.turn_signboard_count = getattr(self, 'turn_signboard_count', 0) + 1
                    self.get_logger().info(f"Signboard crossed during turn a={a}. Count = {self.turn_signboard_count}")

                # Counter for a=3 -> a=4 exit (crossing next signboard exits straight mode)
                if a == 3:
                    self.get_logger().info("Straight mode a=3 complete via next signboard! Resetting a=4.")
                    a = 4
                    self.signboard_count = 0

                self.get_logger().info(f"Signboard seen on side.")
        else:
            self.in_signboard_range = False
        
        # -------------------------------------------------------------
        # 2. EXISTING BUILDING APPROACH LOGIC
        # -------------------------------------------------------------
        # self.get_logger().info(f"Building STOP MODE {self.approaching_target}")

        if self.approaching_target:
            # Check if an obstacle occupies the ENTIRE stretch of either the right or left sector (within 8.0m radius)
            right_section = message.ranges[int(num_readings * 0.20):int(num_readings * 0.30)]
            left_section = message.ranges[int(num_readings * 0.70):int(num_readings * 0.80)]

            right_full_occupancy = len(right_section) > 0 and all(not math.isinf(r) and not math.isnan(r) and r < 8.0 for r in right_section)
            left_full_occupancy = len(left_section) > 0 and all(not math.isinf(r) and not math.isnan(r) and r < 8.0 for r in left_section)

            if right_full_occupancy or left_full_occupancy:
            
                self.target_speed = 0.0
                self.target_turn = 0.0
                self.halted = True

                if self.reached_msg_sent == False:

                    for i in range(0,5):
                        self.send_server_update(f"{self.current_destination}")
                        self.get_logger().info("sent an message to ")
                        time.sleep(1)
                        if self.ack_msg_recieved == True:
                            self.ack_msg_recieved = False
                            break
                            
                    self.reached_msg_sent = True
                        # Reset ack_msg_sent to False so the buggy waits for the new location ack
                    self.ack_msg_sent = False

                if self.ack_msg_sent == True:
                    self.approaching_target = False  # Reset flag
                    self.ack_msg_sent = False
                    self.reached_msg_sent = False
                    self.halted = False

        #parking logic
        range_max = message.range_max
        if self.hospital_mission_completed == True and self.parking_side != 0:
            if self.parking_side == 1:
                print("----------------------------------Parking For side1 started------------------------------------")
                self.started_parking_manuver = True
                # Reference yaw for the eventual 90 degree turn, taken right here
                self.yaw_at_park = self.current_yaw_2

                if self.started_parking_manuver and not self.rotating_90 and not self.rotation_done:
                    self.target_speed = 0.1
                    self.target_turn = -1.0

                    front_sector = message.ranges[150:210]
                    front_hit = any(self._is_valid(r, range_max) and r < 0.3 for r in front_sector)

                    if front_hit:
                        # Check parked status right when the obstacle first appears
                        if self.check_if_parked(message):
                            return  # check_if_parked already stopped the buggy

                        self.get_logger().info("Obstacle found, not yet parked - starting 90 degree turn.")
                        self.target_speed = -0.1
                        self.target_turn = 1.0
                        self.rotating_90 = True

                # ---- Phase 3: waiting for the 90 degree rotation to finish (handled in odometry_callback) ----
                elif self.rotating_90 and not self.rotation_done:
                    pass

                # ---- Phase 4: straight approach - check parked first, else keep avoiding obstacles ----
                elif self.rotation_done and not self.fully_parked:
                    if self.check_if_parked(message):
                        return  # done, buggy already stopped inside the function

                    front_sector = message.ranges[150:210]  # indices 165 through 195, center at 180
                    valid_readings = [(i, r) for i, r in enumerate(front_sector) if self._is_valid(r, range_max)]

                    SAFE_DIST = 0.9          # start reacting earlier
                    EMERGENCY_DIST = 0.25    # inside this, go full lock + crawl speed
                    MAX_AVOID_TURN = 1.0     # allow full steering authority when close

                    if valid_readings:
                        min_idx, min_dist = min(valid_readings, key=lambda pair: pair[1])
                        actual_index = 165 + min_idx

                        if min_dist < SAFE_DIST:
                            closeness = (SAFE_DIST - min_dist) / SAFE_DIST
                            closeness = max(0.0, min(1.0, closeness))
                            turn_magnitude = (closeness ** 2) * MAX_AVOID_TURN  # quadratic: sharp near-obstacle response

                            if actual_index < 180:
                                print("moving right")
                                self.target_turn = -turn_magnitude   # obstacle left of center -> turn right
                            else:
                                print("moving left")
                                self.target_turn = turn_magnitude  # obstacle right of center -> turn left

                            if min_dist < EMERGENCY_DIST:
                                self.target_turn = 1.0 if actual_index < 180 else -1.0
                                self.target_speed = 0.03  # crawl, don't stop dead (avoid getting stuck)
                            else:
                                # ease speed down as it gets closer, instead of staying flat
                                self.target_speed = 0.1 - (0.07 * closeness)
                        else:
                            print("moving straight")
                            self.target_turn = 0.0
                            self.target_speed = 0.1
                    else:
                        print("moving straight")
                        self.target_turn = 0.0
                        self.target_speed = 0.1
            
        if self.hospital_mission_completed == True and self.parking_side == 0 :
            print("hi")
            print(f"avg pixel value is {self.avg_pixel_value}")
            if self.avg_pixel_value <= 140:
                self.parking_side = 2
                self.get_logger().info(f"parking side is 2")

            # elif self.avg_pixel_value >= 170 and self.avg_pixel_value <=185:
            #     self.parking_side = 1
            #     self.get_logger().info(f"parking side is 1")
            else:
                self.parking_side = 1
                self.get_logger().info(f"parking side is 1")


    def server_communication_callback(self, message):
        """
        Receives coordination commands from the server.
        """
        if message.dest == 1:
            self.get_logger().info(f"Received Server Message: {message.msg}")

            if message.ack == 1:
                if message.msg == "OK":
                    self.get_logger().info("OK msg recieved for parking")
                    self.send_ack_server_update(message.uid)
                    self.ack_msg_recieved = True
                else:
                    self.get_logger().info("Acknowledgement msg from server")

            elif message.ack == 0 and message.msg in ["A","B","C","X","Y","Z","OK"]:
                self.get_logger().info(f"Location Received {message.msg}")
                self.send_ack_server_update(message.uid)

                if message.msg == "OK":
                    self.hospital_mission_completed = True
                    self.get_logger().info("OK msg recieved for completing hospital mission")
                else:
                    self.current_destination = message.msg  # Save target destination
                    self.resolve_pending_turn()


    def send_server_update(self, text_msg):
        """Sends status messages to the server."""
        self._message_counter += 1

        server_msg = ServerCommunication()
        server_msg.src = 1       # Source component: Buggy-1
        server_msg.dest = 2      # Destination component: Server-2
        server_msg.uid = self._message_counter    
        server_msg.ack = 0
        server_msg.msg = text_msg
        self.publisher_server.publish(server_msg)

    def send_ack_server_update(self, uid_value):
        """To send ACK messages to server"""
        server_msg = ServerCommunication()
        server_msg.src = 1       # Source component: Buggy-1
        server_msg.dest = 2      # Destination component: Server-2
        server_msg.uid = uid_value    
        server_msg.ack = 1
        server_msg.msg = ""
        self.publisher_server.publish(server_msg)
        self.ack_msg_sent = True
        

    def qr_detection_callback(self, message):
        """
        Receives QR codes scanned from the buildings.
        If it matches our current target destination, start approaching until wall check triggers.
        """
        self.get_logger().info(f"Heard QR code: {message.data}")
        print(self.current_destination)

        target_mapping_inverse = {
            "A": "PATIENT_1",
            "B": "PATIENT_2",
            "C": "PATIENT_3",
            "X": "HOSPITAL_1",
            "Y": "HOSPITAL_2",
            "Z": "HOSPITAL_3",
        }
        print(target_mapping_inverse[self.current_destination])
        print(f"{{LOC: {target_mapping_inverse[self.current_destination]}}}")
        if message.data == f"{{LOC: {target_mapping_inverse[self.current_destination]}}}" :
            self.get_logger().info(f"Target Destination Matched ({message.data})! Beginning approach for side wall check.")
            self.approaching_target = True

    def hospital_var_callback(self, message):
        """Monitors real-time Hospital Mode status from edge vectors node."""
        self.hospital_var = message.data

    def pixel_val_callback(self, message):
        self.avg_pixel_value = message.data

    def sign_board_callback(self, message): 
        """
        Receives traffic sign boards and STORES the full mapping.
        Then resolves the pending turn for the current destination.
        """
        # self.get_logger().info(f"Heard Sign Board: {message.data}")
        
        # Parse and store the FULL signboard mapping
        self.signboard_map = {}
        parts = message.data.split(';')
        for part in parts:
            if '=' in part:
                letter, direction = part.split('=')
                self.signboard_map[letter.strip()] = direction.strip()
        
        # self.get_logger().info(f"Stored signboard map: {self.signboard_map}")
        
        # Immediately resolve the pending turn for the current destination
        self.resolve_pending_turn()

    def resolve_pending_turn(self):
        """Looks up the current destination in the stored signboard map and sets pending_mode."""
        if not getattr(self, 'signboard_map', None):
            return # No map received yet
            
        target_letter = self.current_destination

        if target_letter and target_letter in self.signboard_map:
            direction = self.signboard_map[target_letter].lower()
            if direction == 'left':
                self.pending_mode = 1
                self.pending_signboard_count = 0
            elif direction == 'right':
                self.pending_mode = 2
                self.pending_signboard_count = 0
            elif direction == 'straight':
                self.pending_mode = 3
                self.pending_signboard_count = 0
            self.get_logger().info(f"Stored pending turn for ({target_letter}) -> {direction.upper()} (Will trigger at junction)")
            
            # Clear stored signboard map so it requires a fresh scan for future turns
            self.signboard_map = None
    
    

    def odom_callback(self, message):
        """Monitors robot heading via Odometry to reset turn states when complete."""
        global a
    
        q = message.pose.pose.orientation
        # Convert quaternion to yaw Euler angle
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)

        if a in [1, 2]:
            if getattr(self, 'reference_yaw', None) is None:
                self.reference_yaw = self.current_yaw
                self.get_logger().info(f"Turn mode a={a} active. Reference yaw: {math.degrees(self.reference_yaw):.1f} deg")
            else:
                # Calculate absolute yaw difference handling wrap-around
                diff = (self.current_yaw - self.reference_yaw + math.pi) % (2 * math.pi) - math.pi
                signboard_ok = getattr(self, 'turn_signboard_count', 0) >= 1
                yaw_ok = abs(diff) >= math.radians(50)

                if yaw_ok and signboard_ok:
                    self.get_logger().info(f"Turn a={a} COMPLETE! Yaw changed by {math.degrees(abs(diff)):.1f} deg AND next signboard crossed. Resetting a=4.")
                    a = 4
                    self.reference_yaw = None
                    self.turn_signboard_count = 0
                elif yaw_ok and not signboard_ok:
                    self.get_logger().info(f"Turn a={a} Yaw >= 50 deg achieved ({math.degrees(abs(diff)):.1f} deg), waiting for next signboard crossing...", throttle_duration_sec=1.0)
                elif signboard_ok and not yaw_ok:
                    self.get_logger().info(f"Turn a={a} Next signboard crossed, waiting for Yaw >= 50 deg (current: {math.degrees(abs(diff)):.1f} deg)...", throttle_duration_sec=1.0)
        else:
            # Not in a turn state (a=1, 2), ensure reference is cleared
            self.reference_yaw = None

    def debug_image_callback(self, message):
        """Draws the target_center_x over the vector debug image."""
        global a
        if getattr(self, 'current_target_x', None) is None:
            return

        np_arr = np.frombuffer(message.data, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        h, w = image.shape[:2]

        target_x = int(self.current_target_x)
        buggy_x = int(w / 2.0)

        # Draw a solid red vertical line for the target center
        cv2.line(image, (target_x, 0), (target_x, h), (0, 0, 255), 3)
        # Draw a solid white vertical line for the buggy's physical center
        cv2.line(image, (buggy_x, int(h*0.75)), (buggy_x, h), (255, 255, 255), 2)
    
        cv2.putText(image, "TARGET", (target_x + 5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Display the current value of 'a' (Mode)
        mode_text = f"Mode a: {a} "
        if a == 1: mode_text += "(LEFT)"
        elif a == 2: mode_text += "(RIGHT)"
        elif a == 3: mode_text += "(STRAIGHT)"
        elif a == 4: mode_text += "(DEFAULT)"
        elif a == 5: mode_text += "(RECOVERY)"
        cv2.putText(image, mode_text, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    
        # Display Yaw info for debugging
        yaw_deg = math.degrees(getattr(self, 'current_yaw', 0.0))
        ref_yaw = getattr(self, 'reference_yaw', None)
        ref_text = f"{math.degrees(ref_yaw):.1f}" if ref_yaw is not None else "None"
        cv2.putText(image, f"Yaw: {yaw_deg:.1f} | Ref: {ref_text}", (10, h - 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Display Obstacle Avoidance Status
        avoidance = getattr(self, 'avoidance_offset', 0.0)
        if avoidance == 1.0:
            cv2.putText(image, "OBSTACLE: SWERVING RIGHT!", (int(w/2) - 180, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)
        elif avoidance == -1.0:
            cv2.putText(image, "OBSTACLE: SWERVING LEFT!", (int(w/2) - 180, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 3)

        out_msg = CompressedImage()
        out_msg.format = "jpeg"
        _, encoded_data = cv2.imencode('.jpg', image)
        out_msg.data = encoded_data.tobytes()
        self.publisher_target_img.publish(out_msg)

    def perform_line_recovery(self, x1, buggy_x, width):
        """
        User-Defined Function: Triggered when the buggy is directly on top of a boundary line.
        Overrides existing targets, steers the buggy back inside the lane, and preserves the active mode (a=4, 1, 2).
        """
        global a
        half_lane = getattr(self, 'last_known_half_width', width * 0.18)
        fixed_offset = width * 0.15

        # Determine direction to steer back inside the lane space
        if x1 < buggy_x:
            # Line is under left wheel -> push target strongly right
            override_target = x1 + half_lane + (fixed_offset * 1.5)
            recovery_dir = "RIGHT"
        else:
            # Line is under right wheel -> push target strongly left
            override_target = x1 - half_lane - (fixed_offset * 1.5)
            recovery_dir = "LEFT"

        self.get_logger().info(
            f"[RECOVERY OVERRIDE] Vehicle on line (x1={x1:.1f})! Pushing {recovery_dir} back inside (Active Mode a={a} preserved).",
            throttle_duration_sec=1.0
        )
        return override_target


def main(args=None):
    rclpy.init(args=args)
    node = LineFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()