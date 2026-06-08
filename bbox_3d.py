#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, PointCloud2, JointState
from geometry_msgs.msg import PointStamped, TransformStamped
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
import tf2_ros
from tf2_geometry_msgs import do_transform_point
from sensor_msgs_py import point_cloud2
import cv2
from cv_bridge import CvBridge
import numpy as np
from robotis_interfaces.msg import MoveL
import time
import threading
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
import sys
import termios


def flush_stdin():
    try:
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        pass


# --- Clockwise(+) yaw (degrees) applied to the gripper command ---
TARGET_YAW_CW_TRIM_DEG = 12.0

# --- Repulsion target-selection tuning (meters / count) ---
EXTENSION_M = 0.03        # 3 cm radial extension outward from the outer circle
N_ANGLES = 180            # angular samples around the circle
HEIGHT_DEADBAND = 0.015   # band must drop more than this below the grasp point to count as open
GRIPPER_IGNORE_ABOVE = 0.25  # drop band samples this far above the grasp point (the robot's own gripper near the wrist camera)

# Gripper-close completion is confirmed from the projected fingertip dots (L_Tip/R_Tip):
# their pixel gap shrinks as the gripper closes. The close finishes when the gap drops
# below GRIPPER_CLOSE_TIP_PX_THRESH, or when it stops shrinking (clamped on the rim / at
# the joint limit). GRIPPER_CLOSE_TIMEOUT_S is a hard fallback so the loop can't hang.
GRIPPER_CLOSE_TIP_PX_THRESH = 18.0   # tips within this many px => treated as fully closed
GRIPPER_CLOSE_STALL_S = 1.5          # gap unchanged this long => settled (gripping/limit)
GRIPPER_CLOSE_TIMEOUT_S = 10.0       # hard cap on the close attempt




import os
import logging
import traceback
from datetime import datetime

class ManualBbox3DNode(Node):
    def __init__(self):
        # Create a run-specific log directory relative to script
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'log')
        run_timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_dir = os.path.join(log_dir, f"run_{run_timestamp}")
        os.makedirs(self.run_dir, exist_ok=True)
        
        log_filename = os.path.join(self.run_dir, f"run_{run_timestamp}.log")
        self.frames_dir = self.run_dir
        self.save_next_frame = False
        self.save_before_gripper = False

        # Set up a dedicated file logger for debugging
        self.file_logger = logging.getLogger("ManualBbox3DNodeFileLogger")
        self.file_logger.setLevel(logging.DEBUG)
        if not self.file_logger.handlers:
            fh = logging.FileHandler(log_filename)
            fh.setLevel(logging.DEBUG)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            fh.setFormatter(formatter)
            self.file_logger.addHandler(fh)

        super().__init__('manual_bbox_3d_node')

        # Intercept ROS2 logging to write to both console and file
        import rclpy.impl.rcutils_logger
        original_find_caller = rclpy.impl.rcutils_logger._find_caller

        def custom_find_caller(frame):
            f = original_find_caller(frame)
            while f and f.f_code.co_name == 'custom_log':
                f = original_find_caller(f.f_back)
            return f

        rclpy.impl.rcutils_logger._find_caller = custom_find_caller

        ros_logger = self.get_logger()
        from rclpy.impl.rcutils_logger import LoggingSeverity
        original_log = ros_logger.log

        def custom_log(message, severity, **kwargs):
            severity_val = int(severity)
            if severity_val >= LoggingSeverity.FATAL:
                self.file_logger.critical(str(message))
            elif severity_val >= LoggingSeverity.ERROR:
                self.file_logger.error(str(message))
            elif severity_val >= LoggingSeverity.WARN:
                self.file_logger.warning(str(message))
            elif severity_val >= LoggingSeverity.INFO:
                self.file_logger.info(str(message))
            else:
                self.file_logger.debug(str(message))
            return original_log(message, severity, **kwargs)

        ros_logger.log = custom_log

        self.get_logger().info(f"Logging initialized. Writing all log outputs to: {log_filename}")
        
        self.bridge = CvBridge()
        
        # 1. Initialize TF2 Buffer and Listener
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Create static TF broadcaster to link robot model's camera_l_link to camera driver's camera_left_link
        self.static_broadcaster = tf2_ros.StaticTransformBroadcaster(self)
        static_transform = TransformStamped()
        static_transform.header.stamp = self.get_clock().now().to_msg()
        static_transform.header.frame_id = 'camera_l_link'
        static_transform.child_frame_id = 'camera_left_link'
        
        static_transform.transform.translation.x = 0.0
        static_transform.transform.translation.y = 0.0
        static_transform.transform.translation.z = 0.0
        static_transform.transform.rotation.x = 0.0
        static_transform.transform.rotation.y = 0.0
        static_transform.transform.rotation.z = 0.0
        static_transform.transform.rotation.w = 1.0
        
        self.static_broadcaster.sendTransform(static_transform)
        
        self.latest_pc_msg = None
        self.processed = False

        # Target position variables for relative adjustments
        self.current_target_x = None
        self.current_target_y = None
        self.current_target_z = None

        # Left wrist camera depth and bounding box states
        self.latest_wrist_cv = None
        self.latest_wrist_depth_msg = None
        self.detected_hole_circle = None
        self.latest_ee_uv = None
        self.wrist_bbox_result = None
        self.proceed_event = None
        self.step2_timer = None
        self.descent_timer = None
        self.verification_timer = None
        self.movement_in_progress = False

        # Gripper tip coordinates projected in wrist camera frame
        self.u_tip_l = None
        self.v_tip_l = None
        self.u_tip_r = None
        self.v_tip_r = None

        # MoveL Publisher for Left Arm
        self.move_pub = self.create_publisher(
            MoveL,
            '/l_goal_move',
            10
        )

        # MoveL Publisher for Right Arm (used to mirror the left arm's initial rest motion)
        self.move_pub_right = self.create_publisher(
            MoveL,
            '/r_goal_move',
            10
        )

        # Switch for the OPTIONAL right-arm STAGE 2 watch move (STAGE 1 straight rest always runs).
        # Declared as a ROS parameter so it can be set at launch / on the CLI without editing code:
        #   ros2 run <pkg> manual_bbox_3d --ros-args -p enable_right_arm:=true
        self.enable_right_arm = self.declare_parameter('enable_right_arm', False).value

        # Track last commanded pose to avoid arm twitching during gripper-only commands
        self.last_commanded_x = None
        self.last_commanded_y = None
        self.last_commanded_z = None
        self.last_commanded_qx = None
        self.last_commanded_qy = None
        self.last_commanded_qz = None
        self.last_commanded_qw = None

        # Publisher for gripper control (gripper joint only, does not conflict with MoveL arm joints)
        self.joint_traj_pub = self.create_publisher(
            JointTrajectory,
            '/leader/joint_trajectory_command_broadcaster_left/joint_trajectory',
            10
        )

        # Subscriber for joint states to get gripper position/effort feedback
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )
        self.latest_gripper_pos = None
        self.latest_gripper_effort = None
        self.latest_gripper_vel = None
        self.gripper_state_lock = threading.Lock()

        # QoS Profile
        self.qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        self.get_logger().info(
            "Manual BBox 3D Node Started!\n"
            "Publishing initial rest position command to left arm first..."
        )

        # Configure camera parameters asynchronously (handled at startup by launch file)
        # self.configure_camera_node()

        # Start the initialization sequence in a separate thread so we don't block the executor
        self.init_thread = threading.Thread(target=self.initialization_sequence)
        self.init_thread.start()

    def joint_state_callback(self, msg):
        try:
            if 'gripper_l_joint1' in msg.name:
                idx = msg.name.index('gripper_l_joint1')
                with self.gripper_state_lock:
                    self.latest_gripper_pos = msg.position[idx]
                    if len(msg.effort) > idx:
                        self.latest_gripper_effort = msg.effort[idx]
                    if len(msg.velocity) > idx:
                        self.latest_gripper_vel = msg.velocity[idx]
        except Exception:
            pass

    @staticmethod
    def _quat_mul(a, b):
        """Hamilton product of two quaternions in (x, y, z, w) order. Returns (x, y, z, w).

        q = a * b applies rotation b in a's local frame after a (a then b-local).
        """
        ax, ay, az, aw = a
        bx, by, bz, bw = b
        return (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        )



    def wait_with_progress(self, duration, target_x=None, target_y=None, target_z=None):
        """Sleeps for duration seconds, logging the current position and error to target every 1 second."""
        start_time = time.time()
        end_time = start_time + duration
        while time.time() < end_time:
            time_left = max(0.0, end_time - time.time())
            sleep_chunk = min(1.0, time_left)
            if sleep_chunk <= 0:
                break
            time.sleep(sleep_chunk)
            
            elapsed = time.time() - start_time
            if target_x is not None and target_y is not None and target_z is not None:
                try:
                    ee_transform = self.tf_buffer.lookup_transform(
                        'base_link',
                        'end_effector_l_link',
                        rclpy.time.Time()
                    )
                    curr = ee_transform.transform.translation
                    err_x = curr.x - target_x
                    err_y = curr.y - target_y
                    err_z = curr.z - target_z
                    dist = np.sqrt(err_x**2 + err_y**2 + err_z**2)
                    self.get_logger().info(
                        f"  [Moving] Time: {elapsed:.1f}s/{duration:.1f}s | "
                        f"EE Pose: X={curr.x:.4f}, Y={curr.y:.4f}, Z={curr.z:.4f} | "
                        f"Error: Dist={dist:.4f}m (dX={err_x:.4f}, dY={err_y:.4f}, dZ={err_z:.4f})"
                    )
                except Exception:
                    self.get_logger().info(
                        f"  [Moving] Time: {elapsed:.1f}s/{duration:.1f}s (TF lookup waiting...)"
                    )
            else:
                self.get_logger().info(
                    f"  [Waiting] Time: {elapsed:.1f}s/{duration:.1f}s"
                )

    def wait_for_movel_subscriber(self, timeout_sec=20.0):
        """Waits for cyclo MoveL controller subscriber on /l_goal_move."""
        start = time.time()
        while (time.time() - start) < timeout_sec:
            sub_count = self.move_pub.get_subscription_count()
            if sub_count > 0:
                self.get_logger().info(
                    f"Detected {sub_count} subscriber(s) on /l_goal_move. Continuing startup."
                )
                return True

            elapsed = time.time() - start
            self.get_logger().info(
                f"Waiting for Cyclo Motion Controller subscriber on /l_goal_move... "
                f"{elapsed:.1f}s/{timeout_sec:.1f}s",
                throttle_duration_sec=2.0
            )
            time.sleep(0.2)

        return self.move_pub.get_subscription_count() > 0

    def publish_movel(self, goal):
        """Publishes a MoveL command and caches its pose to prevent arm movement on gripper-only actions."""
        self.last_commanded_x = goal.pose.pose.position.x
        self.last_commanded_y = goal.pose.pose.position.y
        self.last_commanded_z = goal.pose.pose.position.z
        self.last_commanded_qx = goal.pose.pose.orientation.x
        self.last_commanded_qy = goal.pose.pose.orientation.y
        self.last_commanded_qz = goal.pose.pose.orientation.z
        self.last_commanded_qw = goal.pose.pose.orientation.w
        self.move_pub.publish(goal)

    def initialization_sequence(self):
        # Verify the Cyclo Motion Controller is running by checking for active subscribers on /l_goal_move
        if not self.wait_for_movel_subscriber(timeout_sec=20.0):
            self.get_logger().error(
                "\n======================================================================\n"
                "CRITICAL ERROR: Cyclo Motion Controller is NOT running or offline!\n"
                "No subscription found on '/l_goal_move'.\n"
                "Please launch the motion controller (ai_worker movel) and retry.\n"
                "======================================================================\n"
            )
            # Trigger a clean ROS shutdown
            self.create_timer(0.1, lambda: rclpy.shutdown())
            return

        # --- STAGE 1: Move to straight rest position (pointing forward) ---
        self.get_logger().info("Moving arm to straight rest position...")
        goal_straight = MoveL()
        goal_straight.pose.header.frame_id = 'base_link'
        goal_straight.pose.header.stamp = self.get_clock().now().to_msg()
        goal_straight.pose.pose.position.x = 0.8599
        goal_straight.pose.pose.position.y = 0.2275
        goal_straight.pose.pose.position.z = 1.2960
        goal_straight.pose.pose.orientation.x = 0.0000
        goal_straight.pose.pose.orientation.y = -0.6816
        goal_straight.pose.pose.orientation.z = 0.0000
        goal_straight.pose.pose.orientation.w = 0.7317
        goal_straight.time_from_start.sec = 5
        goal_straight.time_from_start.nanosec = 0
        goal_straight.gripper_position = -1.0  # no gripper change

        self.publish_movel(goal_straight)
        self.get_logger().info(
            f"Published initial straight rest position command to /l_goal_move:\n"
            f"  Position: x={goal_straight.pose.pose.position.x:.4f}, y={goal_straight.pose.pose.position.y:.4f}, z={goal_straight.pose.pose.position.z:.4f}\n"
            f"  Orientation: x={goal_straight.pose.pose.orientation.x:.4f}, y={goal_straight.pose.pose.orientation.y:.4f}, z={goal_straight.pose.pose.orientation.z:.4f}, w={goal_straight.pose.pose.orientation.w:.4f}"
        )

        # Mirror the same rest motion to the RIGHT arm (symmetric across the sagittal plane).
        # This straight rest pose runs ALWAYS (independent of self.enable_right_arm) so the right
        # arm faces straight even when watching is disabled.
        # Position: y is negated. Orientation: reflection across the xz-plane maps
        # (qx, qy, qz, qw) -> (-qx, qy, -qz, qw).
        goal_straight_right = MoveL()
        goal_straight_right.pose.header.frame_id = 'base_link'
        goal_straight_right.pose.header.stamp = self.get_clock().now().to_msg()
        goal_straight_right.pose.pose.position.x = goal_straight.pose.pose.position.x
        goal_straight_right.pose.pose.position.y = -goal_straight.pose.pose.position.y
        goal_straight_right.pose.pose.position.z = goal_straight.pose.pose.position.z
        goal_straight_right.pose.pose.orientation.x = -goal_straight.pose.pose.orientation.x
        goal_straight_right.pose.pose.orientation.y = goal_straight.pose.pose.orientation.y
        goal_straight_right.pose.pose.orientation.z = -goal_straight.pose.pose.orientation.z
        goal_straight_right.pose.pose.orientation.w = goal_straight.pose.pose.orientation.w
        goal_straight_right.time_from_start.sec = goal_straight.time_from_start.sec
        goal_straight_right.time_from_start.nanosec = goal_straight.time_from_start.nanosec
        goal_straight_right.gripper_position = -1.0  # no gripper change

        self.move_pub_right.publish(goal_straight_right)
        self.get_logger().info(
            f"Published initial straight rest position command to /r_goal_move:\n"
            f"  Position: x={goal_straight_right.pose.pose.position.x:.4f}, y={goal_straight_right.pose.pose.position.y:.4f}, z={goal_straight_right.pose.pose.position.z:.4f}\n"
            f"  Orientation: x={goal_straight_right.pose.pose.orientation.x:.4f}, y={goal_straight_right.pose.pose.orientation.y:.4f}, z={goal_straight_right.pose.pose.orientation.z:.4f}, w={goal_straight_right.pose.pose.orientation.w:.4f}"
        )

        self.get_logger().info("Waiting 5.5 seconds to reach straight rest position...")
        self.wait_with_progress(5.5, 0.8548, 0.2275, 1.2976)

        self.get_logger().info("Opening gripper...")
        start_time = time.time()
        while time.time() - start_time < 5.0:
            self.control_gripper_via_trajectory(0.0)
            time.sleep(0.02)
        start_time = time.time()
        while time.time() - start_time < 0.5:
            self.control_gripper_via_trajectory(1.1)
            time.sleep(0.02)
        self.get_logger().info("Gripper open complete.")

        # --- STAGE 2: Prompt and move to target ZED position ---
        x_target = 0.4500
        y_target = 0.2000
        z_base = 0.9538
        z_ee = z_base + 0.25
        z_wrist = z_ee + 0.2146  # = 1.4484

        # Look up current EE pose to print it
        left_ee_pos = None
        left_ee_ori = None
        try:
            ee_transform = self.tf_buffer.lookup_transform(
                'base_link',
                'end_effector_l_link',
                rclpy.time.Time()
            )
            left_ee_pos = ee_transform.transform.translation
            left_ee_ori = ee_transform.transform.rotation
        except Exception as e:
            self.get_logger().warn(f"Could not look up left end effector transform: {e}")

        # Format combined print output
        output_str = "\n=================================================="
        if left_ee_pos is not None and left_ee_ori is not None:
            output_str += (
                f"\nLeft End Effector Pose (base_link):"
                f"\n  Position:    x={left_ee_pos.x:.4f}, y={left_ee_pos.y:.4f}, z={left_ee_pos.z:.4f} meters"
                f"\n  Orientation: x={left_ee_ori.x:.4f}, y={left_ee_ori.y:.4f}, z={left_ee_ori.z:.4f}, w={left_ee_ori.w:.4f}"
            )
        else:
            output_str += "\nLeft End Effector Pose (base_link): [Unavailable]"
            
        output_str += (
            f"\n--------------------------------------------------"
            f"\nTarget 3D Position (base_link, Z + 25cm offset):"
            f"\n  X={x_target:.4f}, Y={y_target:.4f}, Z={z_base:.4f} + 0.2500 = {z_ee:.4f} meters"
            f"\n=================================================="
        )
        self.get_logger().info(output_str)

        try:
            flush_stdin()
            user_input = input("\nSend MoveL command to left arm? [y/N]: ").strip().lower()
            if user_input in ['y', 'yes']:
                # Construct MoveL command
                goal = MoveL()
                goal.pose.header.frame_id = 'base_link'
                goal.pose.header.stamp = self.get_clock().now().to_msg()
                
                goal.pose.pose.position.x = x_target
                goal.pose.pose.position.y = y_target
                goal.pose.pose.position.z = z_wrist

                # Slightly pitch toward the wall instead of looking straight down at the floor
                goal.pose.pose.orientation.x = 0.0
                goal.pose.pose.orientation.y = -0.1305
                goal.pose.pose.orientation.z = 0.0
                goal.pose.pose.orientation.w = 0.9914

                goal.time_from_start.sec = 7
                goal.time_from_start.nanosec = 0
                goal.gripper_position = -1.0  # no gripper change

                self.publish_movel(goal)
                self.get_logger().info(f"Published MoveL command to /l_goal_move: Wrist X={x_target:.4f}, Y={y_target:.4f}, Z={z_wrist:.4f} (EE X={x_target:.4f}, Y={y_target:.4f}, Z={z_ee:.4f}) with 7.0s duration.")

                # OPTIONAL: move the RIGHT arm to WATCH the left arm during STAGE 2. This whole
                # move is gated by self.enable_right_arm - when disabled, the right arm simply
                # stays at its STAGE 1 straight rest (no STAGE 2 command). When enabled, it goes to
                # a mirrored position (y negated) and tilts the camera toward +Y (about wrist X),
                # then rolls 90 deg CCW about the camera's view axis (local Z).
                if self.enable_right_arm:
                    RIGHT_WATCH_TILT_X = 1.0       # ~57 deg; tilt toward the left arm (flip sign if it faces away)
                    RIGHT_WATCH_ROLL = np.pi / 2.0  # +90 deg CCW roll about the camera view axis (negate to flip)
                    q_tilt = (np.sin(RIGHT_WATCH_TILT_X / 2.0), 0.0, 0.0, np.cos(RIGHT_WATCH_TILT_X / 2.0))
                    q_roll = (0.0, 0.0, np.sin(RIGHT_WATCH_ROLL / 2.0), np.cos(RIGHT_WATCH_ROLL / 2.0))
                    qx, qy, qz, qw = self._quat_mul(q_tilt, q_roll)

                    goal_right = MoveL()
                    goal_right.pose.header.frame_id = 'base_link'
                    goal_right.pose.header.stamp = self.get_clock().now().to_msg()
                    goal_right.pose.pose.position.x = goal.pose.pose.position.x
                    goal_right.pose.pose.position.y = -goal.pose.pose.position.y
                    goal_right.pose.pose.position.z = goal.pose.pose.position.z
                    goal_right.pose.pose.orientation.x = float(qx)
                    goal_right.pose.pose.orientation.y = float(qy)
                    goal_right.pose.pose.orientation.z = float(qz)
                    goal_right.pose.pose.orientation.w = float(qw)
                    goal_right.time_from_start.sec = goal.time_from_start.sec
                    goal_right.time_from_start.nanosec = goal.time_from_start.nanosec
                    goal_right.gripper_position = -1.0  # no gripper change

                    self.move_pub_right.publish(goal_right)
                    self.get_logger().info(f"Published RIGHT arm WATCH MoveL to /r_goal_move (tilt_x={RIGHT_WATCH_TILT_X:.3f}, roll={RIGHT_WATCH_ROLL:.3f}): X={goal_right.pose.pose.position.x:.4f}, Y={goal_right.pose.pose.position.y:.4f}, Z={goal_right.pose.pose.position.z:.4f} with 5.0s duration.")
                else:
                    self.get_logger().info("Right arm STAGE 2 skipped (enable_right_arm=False); staying at straight rest.")
                # Sleep briefly to ensure DDS sends the message
                time.sleep(0.5)

                self.get_logger().info("Waiting 5.0 seconds for Stage 2 movement to complete...")
                self.wait_with_progress(7.0, x_target, y_target, z_ee)

                self.get_logger().info("Waiting 3.0 seconds for arm to settle completely...")
                time.sleep(3.0)

                # Verification
                self.trigger_pose_verification(x_target, y_target, z_ee)

                # Store variables for subsequent relative Z adjustments
                self.current_target_x = x_target
                self.current_target_y = y_target
                self.current_target_z = z_ee

                # Dynamic parameter configuration is handled at startup by the launch file;
                # calling it dynamically can cause realsense2_camera node crash (SIGSEGV).
                #self.configure_camera_node()

                self.get_logger().info("Transitioning to Left Wrist Camera phase. Subscribing to RGB and Depth...")
                self.wrist_image_sub = self.create_subscription(
                    Image,
                    '/camera_left/camera_left/color/image_rect_raw',
                    self.wrist_image_callback,
                    self.qos_profile
                )
                self.wrist_depth_sub = self.create_subscription(
                    Image,
                    '/camera_left/camera_left/aligned_depth_to_color/image_raw',
                    self.wrist_depth_callback,
                    self.qos_profile
                )
            else:
                self.get_logger().info("Publish cancelled by user. Shutting down node...")
                self.create_timer(0.2, lambda: rclpy.shutdown())
        except Exception as e:
            self.get_logger().error(f"Error reading user input or publishing: {e}")
            self.create_timer(0.2, lambda: rclpy.shutdown())
    def configure_camera_node(self):
        """Asynchronously configures the camera node: disables colorizer and enables depth alignment."""
        client = self.create_client(SetParameters, '/camera_left/camera_left/set_parameters')
        
        if not client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn(
                "Set parameters service not available for '/camera_left/camera_left'. "
                "Camera parameters may not be configured automatically."
            )
            return

        req = SetParameters.Request()
        
        val_colorizer = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=False)
        param_colorizer = Parameter(name='colorizer.enable', value=val_colorizer)
        
        val_align = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=True)
        param_align = Parameter(name='align_depth.enable', value=val_align)
        
        req.parameters = [param_colorizer, param_align]
        
        self.get_logger().info("Requesting camera reconfiguration: Disabling colorizer, Enabling depth alignment...")
        future = client.call_async(req)
        
        def callback(fut):
            try:
                response = fut.result()
                for i, res in enumerate(response.results):
                    param_name = req.parameters[i].name
                    if not res.successful:
                        self.get_logger().error(f"Failed to set camera parameter '{param_name}': {res.reason}")
                    else:
                        self.get_logger().info(f"Successfully configured camera parameter '{param_name}'.")
            except Exception as e:
                self.get_logger().error(f"Failed to configure camera parameters: {e}")
                
        future.add_done_callback(callback)

    def wrist_depth_callback(self, msg):
        self.latest_wrist_depth_msg = msg

    def wrist_image_callback(self, msg):
        try:
            self._wrist_image_callback_impl(msg)
        except Exception as e:
            self.get_logger().error(f"Error in wrist_image_callback: {e}\n{traceback.format_exc()}")

    def _wrist_image_callback_impl(self, msg):
        try:
            cv_img = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert wrist image: {e}")
            return

        # Keep a clean copy for ROI selection and cross-thread detection
        cv_img_clean = cv_img.copy()
        self.latest_wrist_cv = cv_img_clean

        fx = 216.7216
        fy = 216.7216
        cx = 212.8105
        cy = 120.7303
        h, w_img, _ = cv_img.shape

        u_tip_l, v_tip_l = None, None
        u_tip_r, v_tip_r = None, None

        # Project and overlay Left Gripper Finger Tip (gripper_l_rh_p12_rn_l2 + local offset)
        try:
            tip_l_in_cam = self.tf_buffer.lookup_transform(
                'camera_left_color_optical_frame',
                'gripper_l_rh_p12_rn_l2',
                rclpy.time.Time()
            )
            point_local = PointStamped()
            point_local.header.frame_id = 'gripper_l_rh_p12_rn_l2'
            point_local.header.stamp = rclpy.time.Time().to_msg()
            point_local.point.x = 0.0
            point_local.point.y = 0.0
            point_local.point.z = 0.066
            point_in_cam = do_transform_point(point_local, tip_l_in_cam)
            tx, ty, tz = point_in_cam.point.x, point_in_cam.point.y, point_in_cam.point.z
            if tz > 0.01:
                u = int(fx * tx / tz + cx)
                v = int(fy * ty / tz + cy)
                if 0 <= u < w_img and 0 <= v < h:
                    cv2.circle(cv_img, (u, v), 4, (0, 255, 0), -1, cv2.LINE_AA)
                    cv2.putText(cv_img, "L_Tip", (u - 15, v + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)
                    u_tip_l, v_tip_l = u, v
        except Exception:
            pass

        # Project and overlay Right Gripper Finger Tip (gripper_l_rh_p12_rn_r2 + local offset)
        try:
            tip_r_in_cam = self.tf_buffer.lookup_transform(
                'camera_left_color_optical_frame',
                'gripper_l_rh_p12_rn_r2',
                rclpy.time.Time()
            )
            point_local = PointStamped()
            point_local.header.frame_id = 'gripper_l_rh_p12_rn_r2'
            point_local.header.stamp = rclpy.time.Time().to_msg()
            point_local.point.x = 0.0
            point_local.point.y = 0.0
            point_local.point.z = 0.066
            point_in_cam = do_transform_point(point_local, tip_r_in_cam)
            tx, ty, tz = point_in_cam.point.x, point_in_cam.point.y, point_in_cam.point.z
            if tz > 0.01:
                u = int(fx * tx / tz + cx)
                v = int(fy * ty / tz + cy)
                if 0 <= u < w_img and 0 <= v < h:
                    cv2.circle(cv_img, (u, v), 4, (0, 255, 0), -1, cv2.LINE_AA)
                    cv2.putText(cv_img, "R_Tip", (u - 15, v + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1, cv2.LINE_AA)
                    u_tip_r, v_tip_r = u, v
        except Exception:
            pass

        self.u_tip_l = u_tip_l
        self.v_tip_l = v_tip_l
        self.u_tip_r = u_tip_r
        self.v_tip_r = v_tip_r

        # Draw pink EE point at midpoint of the two gripper tips
        if u_tip_l is not None and v_tip_l is not None and u_tip_r is not None and v_tip_r is not None:
            u_ee = (u_tip_l + u_tip_r) // 2
            v_ee = (v_tip_l + v_tip_r) // 2
            self.latest_ee_uv = (u_ee, v_ee)
            cv2.circle(cv_img, (u_ee, v_ee), 5, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(cv_img, (u_ee, v_ee), 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(cv_img, "EE", (u_ee + 8, v_ee - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1, cv2.LINE_AA)

        # Create overlay text
        cv2.putText(cv_img, "Press 'b' to draw new BBox", (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(cv_img, "Press 'q' or Esc to quit", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

        curr_target_z = self.current_target_z
        if curr_target_z is not None:
            cv2.putText(cv_img, f"Current Target Z: {curr_target_z:.4f} m", (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        # Retrieve thread-safe local copies of shared attributes
        bbox_res = self.wrist_bbox_result
        hole_circle = self.detected_hole_circle
        proc_ev = self.proceed_event

        # Overlay drawn bounding box if it exists
        if bbox_res is not None:
            rx, ry, rw, rh = bbox_res['roi']
            cv2.rectangle(cv_img, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2, cv2.LINE_AA)
            
            # Draw middle concentric circle if detected (Yellow)
            outer_c = bbox_res.get('outer_circle')
            inner_c = bbox_res.get('inner_circle')
            
            if outer_c is not None and inner_c is not None:
                ocx, ocy, orad = outer_c
                icx, icy, irad = inner_c
                
                # Compute common center and middle radius
                mcx = int((ocx + icx) / 2.0)
                mcy = int((ocy + icy) / 2.0)
                mrad = int((orad + irad) / 2.0)
                
                # Draw Blue outer circle
                cv2.circle(cv_img, (rx + ocx, ry + ocy), orad, (255, 0, 0), 2, cv2.LINE_AA)
                cv2.drawMarker(cv_img, (rx + ocx, ry + ocy), (255, 0, 0), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
                
                # Draw Red inner circle
                cv2.circle(cv_img, (rx + icx, ry + icy), irad, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(cv_img, (rx + icx, ry + icy), (0, 0, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
                
                # Draw Yellow middle circle
                cv2.circle(cv_img, (rx + mcx, ry + mcy), mrad, (0, 255, 255), 2, cv2.LINE_AA)
                cv2.drawMarker(cv_img, (rx + mcx, ry + mcy), (0, 255, 255), cv2.MARKER_CROSS, 8, 1, cv2.LINE_AA)
                
                # Plot the end effector projection and the closest point on the middle circle
                u_ee = bbox_res.get('u_ee')
                v_ee = bbox_res.get('v_ee')
                u_closest = bbox_res.get('u_closest')
                v_closest = bbox_res.get('v_closest')
                
                if u_ee is not None and v_ee is not None and u_closest is not None and v_closest is not None:
                    # Draw projected EE as Magenta circle
                    cv2.circle(cv_img, (int(u_ee), int(v_ee)), 6, (255, 0, 255), -1, cv2.LINE_AA)
                    cv2.putText(cv_img, "EE Proj", (int(u_ee) + 8, int(v_ee) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
                    
                    # Draw closest point on middle circle as Cyan circle
                    cv2.circle(cv_img, (int(u_closest), int(v_closest)), 6, (255, 255, 0), -1, cv2.LINE_AA)
                    cv2.putText(cv_img, "Closest Pt", (int(u_closest) + 8, int(v_closest) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
                    
                    # Draw a solid Cyan line connecting them
                    cv2.line(cv_img, (int(u_ee), int(v_ee)), (int(u_closest), int(v_closest)), (255, 255, 0), 2, cv2.LINE_AA)

            # Draw BOTH gripper orientation glyphs at the target so they can be compared:
            #   GRAY   = pure radial alignment (no trim)
            #   ORANGE = commanded pose (radial + TARGET_YAW_CW_TRIM_DEG clockwise) that 'g' uses
            #   white finger ticks at the jaw ends, green heading stub = local X (tangent)
            g_base = bbox_res.get('glyph_base')
            g_trim = bbox_res.get('glyph_trim')
            t_yaw = bbox_res.get('target_yaw')

            # Reference (no-trim) glyph drawn first, thin and gray
            if g_base is not None and g_base['jaw_a'] is not None and g_base['jaw_b'] is not None:
                cv2.line(cv_img, g_base['jaw_a'], g_base['jaw_b'], (160, 160, 160), 1, cv2.LINE_AA)
                if g_base['center'] is not None and g_base['heading'] is not None:
                    cv2.arrowedLine(cv_img, g_base['center'], g_base['heading'], (160, 160, 160), 1, cv2.LINE_AA, tipLength=0.3)
                cv2.putText(cv_img, "radial (no trim)", (g_base['jaw_a'][0] + 6, g_base['jaw_a'][1] - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (160, 160, 160), 1, cv2.LINE_AA)

            # Commanded (trimmed) glyph drawn on top, thick and orange
            if g_trim is not None and g_trim['jaw_a'] is not None and g_trim['jaw_b'] is not None:
                cv2.line(cv_img, g_trim['jaw_a'], g_trim['jaw_b'], (0, 165, 255), 2, cv2.LINE_AA)
                cv2.circle(cv_img, g_trim['jaw_a'], 4, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(cv_img, g_trim['jaw_b'], 4, (255, 255, 255), -1, cv2.LINE_AA)
                if g_trim['center'] is not None and g_trim['heading'] is not None:
                    cv2.arrowedLine(cv_img, g_trim['center'], g_trim['heading'], (0, 255, 0), 2, cv2.LINE_AA, tipLength=0.3)
                if g_trim['center'] is not None and t_yaw is not None:
                    trim_deg = bbox_res.get('trim_deg', TARGET_YAW_CW_TRIM_DEG)
                    trim_dir = "CCW" if trim_deg < 0 else "CW"
                    trim_val = abs(trim_deg)
                    cv2.putText(cv_img, f"Target Yaw: {np.degrees(t_yaw):.1f} deg ({trim_dir} {trim_val:.0f})",
                                (g_trim['center'][0] + 8, g_trim['center'][1] + 16),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1, cv2.LINE_AA)

            x_b = bbox_res['x']
            y_b = bbox_res['y']
            z_b = bbox_res['z']
            z_b_offset = z_b + 0.05
            
            curr_x = bbox_res.get('curr_x')
            curr_y = bbox_res.get('curr_y')
            curr_z = bbox_res.get('curr_z')
            
            # Print closest point coordinates on the image too if available
            closest_x = bbox_res.get('closest_x')
            closest_y = bbox_res.get('closest_y')
            closest_z = bbox_res.get('closest_z')
            
            if curr_x is not None:
                cv2.putText(cv_img, f"Current EE: X={curr_x:.4f}, Y={curr_y:.4f}, Z={curr_z:.4f}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
                cv2.putText(cv_img, f"Target: X={x_b:.4f}, Y={y_b:.4f}, Z={z_b:.4f}+0.25={z_b_offset:.4f}", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                if closest_x is not None:
                    cv2.putText(cv_img, f"Closest Pt: X={closest_x:.4f}, Y={closest_y:.4f}, Z={closest_z:.4f}", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
                    cv2.putText(cv_img, "Press 'g' to Go to target", (20, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                else:
                    cv2.putText(cv_img, "Press 'g' to Go to target", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            else:
                cv2.putText(cv_img, f"Target: X={x_b:.4f}, Y={y_b:.4f}, Z={z_b:.4f}+0.25={z_b_offset:.4f}", (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                if closest_x is not None:
                    cv2.putText(cv_img, f"Closest Pt: X={closest_x:.4f}, Y={closest_y:.4f}, Z={closest_z:.4f}", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1, cv2.LINE_AA)
                    cv2.putText(cv_img, "Press 'g' to Go to target", (20, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
                else:
                    cv2.putText(cv_img, "Press 'g' to Go to target", (20, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

        # Overlay detected hole circles from step 2.5 detection
        if hole_circle is not None:
            d_outer, d_inner, d_cx, d_cy = hole_circle
            d_ocx, d_ocy, d_orad = d_outer
            cv2.circle(cv_img, (d_ocx, d_ocy), d_orad, (255, 0, 0), 2, cv2.LINE_AA)
            if d_inner is not None:
                d_icx, d_icy, d_irad = d_inner
                cv2.circle(cv_img, (d_icx, d_icy), d_irad, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(cv_img, (d_cx, d_cy), 6, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.drawMarker(cv_img, (d_cx, d_cy), (0, 255, 255), cv2.MARKER_CROSS, 12, 1, cv2.LINE_AA)
            cv2.putText(cv_img, f"Hole ({d_cx},{d_cy})", (d_cx + 8, d_cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)

        # Proceed prompt when waiting for user confirmation
        if proc_ev is not None and not proc_ev.is_set():
            cv2.putText(cv_img, "Press 'y' to proceed with XY correction",
                        (20, cv_img.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 2, cv2.LINE_AA)

        # Show wrist camera image
        window_name = "Left Wrist Camera View"
        cv2.imshow(window_name, cv_img)

        # Save frame once when the circle is calculated
        if getattr(self, 'save_next_frame', False):
            self.save_next_frame = False
            frame_filename = os.path.join(self.frames_dir, "frame_2_after_calculation.jpg")
            try:
                cv2.imwrite(frame_filename, cv_img)
                self.get_logger().info(f"Saved calculated circle frame to: {frame_filename}")
            except Exception as e:
                self.get_logger().error(f"Failed to save frame: {e}")

        # Save frame once right before closing the gripper
        if getattr(self, 'save_before_gripper', False):
            self.save_before_gripper = False
            frame_filename = os.path.join(self.frames_dir, "frame_3_before_gripper.jpg")
            try:
                cv2.imwrite(frame_filename, cv_img)
                self.get_logger().info(f"Saved before-gripper frame to: {frame_filename}")
            except Exception as e:
                self.get_logger().error(f"Failed to save frame: {e}")

        # Fresh yaw compass: current (live TF) vs radial vs CW-trimmed target
        self.draw_yaw_compass(bbox_res)

        # Non-blocking check for key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('y'):
            if proc_ev is not None:
                proc_ev.set()
                self.detected_hole_circle = None
        elif key == ord('b'):
            self.get_logger().info("Select bounding box in the wrist camera window. Press ENTER or SPACE to confirm.")
            # Open ROI selection on a clean image copy
            window_name_roi = "Select BBox on Wrist View"
            roi = cv2.selectROI(window_name_roi, cv_img_clean, fromCenter=False, showCrosshair=True)
            cv2.destroyWindow(window_name_roi)
            
            x, y, w, h = roi
            if w > 0 and h > 0:
                self.process_wrist_bbox(x, y, w, h, cv_img_clean)
        elif key == ord('g'):
            self.go_to_wrist_target()
        elif key in [ord('q'), 27]:  # 'q' or Esc
            self.get_logger().info("Quitting wrist camera viewer and shutting down...")
            cv2.destroyWindow(window_name)
            try:
                cv2.destroyWindow("Yaw Compass")
            except Exception:
                pass
            self.destroy_subscription(self.wrist_image_sub)
            self.destroy_subscription(self.wrist_depth_sub)
            self.create_timer(0.2, lambda: rclpy.shutdown())

    def draw_yaw_compass(self, bbox_res):
        """Renders a fresh top-down yaw dial each frame, comparing the CURRENT gripper yaw
        (live from end_effector_l_link TF) against the radial (no-trim) and CW-trimmed target
        yaws (frozen in wrist_bbox_result). Angles are rotations about base Z (CCW-positive),
        drawn with +X to the right and +Y up. Shown in a separate 'Yaw Compass' window."""
        try:
            W, H = 300, 360
            cxp, cyp, R = W // 2, 140, 110
            img = np.zeros((H, W, 3), dtype=np.uint8)

            cv2.putText(img, "Yaw Compass (base_link Z)", (10, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            # Dial circle + 30-deg ticks
            cv2.circle(img, (cxp, cyp), R, (80, 80, 80), 1, cv2.LINE_AA)
            for ang_deg in range(0, 360, 30):
                a = np.radians(ang_deg)
                p1 = (int(cxp + (R - 8) * np.cos(a)), int(cyp - (R - 8) * np.sin(a)))
                p2 = (int(cxp + R * np.cos(a)), int(cyp - R * np.sin(a)))
                cv2.line(img, p1, p2, (80, 80, 80), 1, cv2.LINE_AA)
            # Rotate the whole dial drawing +90 deg CCW so the arrows line up with the camera view.
            VIEW_OFFSET = np.pi / 2.0

            def _endpoint(angle, length):
                a = angle + VIEW_OFFSET
                return (int(cxp + length * np.cos(a)), int(cyp - length * np.sin(a)))

            xlbl = _endpoint(0.0, R + 10)
            ylbl = _endpoint(np.pi / 2.0, R + 10)
            cv2.putText(img, "+X", (xlbl[0] - 8, xlbl[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)
            cv2.putText(img, "+Y", (ylbl[0] - 8, ylbl[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1, cv2.LINE_AA)

            def draw_arrow(angle, color, length, thickness):
                if angle is None:
                    return
                cv2.arrowedLine(img, (cxp, cyp), _endpoint(angle, length), color, thickness, cv2.LINE_AA, tipLength=0.12)

            # Current yaw from live TF (rotation about base Z)
            current_yaw = None
            try:
                ee_tf = self.tf_buffer.lookup_transform('base_link', 'end_effector_l_link', rclpy.time.Time())
                q = ee_tf.transform.rotation
                current_yaw = float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y),
                                               1.0 - 2.0 * (q.y * q.y + q.z * q.z)))
            except Exception:
                pass

            # Radial (no-trim) and CW-trimmed target yaws, frozen at bbox time
            base_yaw = None
            target_yaw = None
            if bbox_res is not None:
                base_yaw = bbox_res.get('base_yaw')
                target_yaw = bbox_res.get('target_yaw')

            # radial (gray) under, cw target (orange), current (green) on top
            draw_arrow(base_yaw, (160, 160, 160), R - 10, 1)
            draw_arrow(target_yaw, (0, 165, 255), R, 2)
            draw_arrow(current_yaw, (0, 255, 0), R - 28, 2)

            def fmt(v):
                return f"{np.degrees(v):+.1f} deg" if v is not None else "n/a"

            y0 = cyp + R + 26
            cv2.putText(img, f"current (TF): {fmt(current_yaw)}", (10, y0),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.putText(img, f"radial      : {fmt(base_yaw)}", (10, y0 + 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)
            trim_deg = bbox_res.get('trim_deg', TARGET_YAW_CW_TRIM_DEG) if bbox_res is not None else TARGET_YAW_CW_TRIM_DEG
            trim_dir = "ccw" if trim_deg < 0 else "cw"
            trim_val = abs(trim_deg)
            cv2.putText(img, f"{trim_dir}{int(trim_val)} target  : {fmt(target_yaw)}", (10, y0 + 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)
            if current_yaw is not None and target_yaw is not None:
                err = np.arctan2(np.sin(target_yaw - current_yaw), np.cos(target_yaw - current_yaw))
                cv2.putText(img, f"err to target: {np.degrees(err):+.1f} deg", (10, y0 + 66),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("Yaw Compass", img)
        except Exception as e:
            self.get_logger().error(f"Error in draw_yaw_compass: {e}\n{traceback.format_exc()}")

    def process_wrist_bbox(self, x, y, w, h, cv_img_clean):
        # Save frame before any circle detection
        frame_filename_before = os.path.join(self.run_dir, "frame_1_before_detection.jpg")
        try:
            cv2.imwrite(frame_filename_before, cv_img_clean)
            self.get_logger().info(f"Saved pre-detection frame to: {frame_filename_before}")
        except Exception as e:
            self.get_logger().error(f"Failed to save pre-detection frame: {e}")

        if self.latest_wrist_depth_msg is None:
            self.get_logger().error("Cannot compute 3D target: No depth frame received from wrist camera yet.")
            return

        depth_msg = self.latest_wrist_depth_msg
        color_w = cv_img_clean.shape[1]
        color_h = cv_img_clean.shape[0]
        
        # Convert depth image using CvBridge
        try:
            depth_img = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f"Failed to convert wrist depth image: {e}")
            return

        # Map ROI to depth image coordinates
        scale_u = depth_img.shape[1] / float(color_w)
        scale_v = depth_img.shape[0] / float(color_h)
        
        # Decode depth to meters
        depth_m = self._decode_depth_to_meters(depth_img)
        if np.all(np.isnan(depth_m)):
            self.get_logger().error("Selected wrist ROI contains only invalid/NaN depth values.")
            return

        # Estimate rough depth z_rough from the ROI to calculate expected inner radius
        x_d_start = int(round(x * scale_u))
        x_d_end = int(round((x + w) * scale_u))
        y_d_start = int(round(y * scale_v))
        y_d_end = int(round((y + h) * scale_v))
        
        # Clamp coordinates to depth image dimensions
        H_depth, W_depth = depth_m.shape
        x_d_start = max(0, min(W_depth - 1, x_d_start))
        x_d_end = max(0, min(W_depth - 1, x_d_end))
        y_d_start = max(0, min(H_depth - 1, y_d_start))
        y_d_end = max(0, min(H_depth - 1, y_d_end))
        
        roi_depths = depth_m[y_d_start:y_d_end+1, x_d_start:x_d_end+1]
        valid_roi_depths = roi_depths[np.isfinite(roi_depths)]
        if len(valid_roi_depths) > 0:
            z_rough = float(np.median(valid_roi_depths))
        else:
            z_rough = 0.35 # typical camera height (35cm) fallback
            
        # Color focal length is fx = 216.7216. Expected inner radius (2.5cm physical) in color pixels:
        r_expected_inner = (216.7216 * 0.025) / z_rough
        self.get_logger().info(f"Rough ROI depth = {z_rough:.4f} m, expected inner radius = {r_expected_inner:.1f} px")

        # Resize depth ROI to align pixel-for-pixel with the color image ROI
        roi_depth_aligned = cv2.resize(roi_depths, (w, h), interpolation=cv2.INTER_NEAREST)

        # 1. Run concentric circle detection inside the ROI FIRST using expected inner radius and depth map
        roi_img = cv_img_clean[y:y+h, x:x+w]
        outer_c, inner_c = self.detect_inner_outer_circles(roi_img, r_expected_inner, roi_depth_aligned)

        # 2. Determine target center pixel (u_image, v_image) using detected circles
        mrad = None
        if outer_c is not None:
            if inner_c is not None:
                # Both circles detected: use their common center
                ocx, ocy, orad = outer_c
                icx, icy, irad = inner_c
                mcx = (ocx + icx) / 2.0
                mcy = (ocy + icy) / 2.0
                u_image = x + mcx
                v_image = y + mcy
                mrad = (orad + irad) / 2.0
                self.get_logger().info(f"Concentric circles detected/modeled! Using common center: u={u_image:.1f}, v={v_image:.1f}")
            else:
                # Only outer circle detected: use its center
                ocx, ocy, _ = outer_c
                u_image = x + ocx
                v_image = y + ocy
                self.get_logger().info(f"Single circle detected! Using outer center: u={u_image:.1f}, v={v_image:.1f}")
        else:
            # Fallback: estimate outer and inner circles from the manual bounding box (Incircle fallback)
            self.get_logger().warn(f"No circles detected via image processing. Estimating circles from manual bounding box (Incircle).")
            ocx = w / 2.0
            ocy = h / 2.0
            orad = min(w, h) / 2.0
            irad = orad * 0.5  # Estimate inner circle at 50% radius
            
            outer_c = (int(ocx), int(ocy), int(orad))
            inner_c = (int(ocx), int(ocy), int(irad))
            
            mcx = ocx
            mcy = ocy
            u_image = x + mcx
            v_image = y + mcy
            mrad = (orad + irad) / 2.0

        # Map circle center + radii from color-image pixels to depth-image pixels
        u_center = int(round(u_image * scale_u))
        v_center = int(round(v_image * scale_v))
        mrad_d = mrad * scale_u
        orad_d = orad * scale_u

        # Estimate support plane robustly by fitting a 3D plane to the ring annulus points
        irad_d = (inner_c[2] if inner_c is not None else outer_c[2] * 0.5) * scale_u
        orad_d = outer_c[2] * scale_u
        H_depth, W_depth = depth_m.shape
        u_min = max(0, int(np.floor(u_center - orad_d)))
        u_max = min(W_depth - 1, int(np.ceil(u_center + orad_d)))
        v_min = max(0, int(np.floor(v_center - orad_d)))
        v_max = min(H_depth - 1, int(np.ceil(v_center + orad_d)))

        grid_u, grid_v = np.meshgrid(np.arange(u_min, u_max + 1), np.arange(v_min, v_max + 1))
        dist_sq = (grid_u - u_center) ** 2 + (grid_v - v_center) ** 2
        annulus_mask = (dist_sq >= irad_d ** 2) & (dist_sq <= orad_d ** 2)

        # Retrieve coordinates of all valid pixels in the annulus
        roi_depth = depth_m[v_min:v_max + 1, u_min:u_max + 1]
        valid_mask = annulus_mask & np.isfinite(roi_depth)
        v_idx, u_idx = np.where(valid_mask)
        
        u_p = u_idx + u_min
        v_p = v_idx + v_min
        z_p = depth_m[v_p, u_p]

        # Intrinsics (depth image)
        fx = 216.7216
        fy = 216.4751
        cx = 212.8291
        cy = 119.8115

        def depth_at_nearest(u, v):
            """Depth (m) at the nearest valid pixel to (u, v); NaN if none nearby.
            A single real sample, never an average."""
            iu = int(round(u))
            iv = int(round(v))
            for rad in range(0, 6):
                for dv in range(-rad, rad + 1):
                    for du in range(-rad, rad + 1):
                        if max(abs(du), abs(dv)) != rad:
                            continue
                        pu, pv = iu + du, iv + dv
                        if 0 <= pu < depth_m.shape[1] and 0 <= pv < depth_m.shape[0]:
                            z = depth_m[pv, pu]
                            if np.isfinite(z):
                                return float(z)
            return float('nan')

        # Initialize plane parameters for z = A*x + B*y + C
        A, B, C = 0.0, 0.0, 0.0
        plane_fitted = False

        if len(z_p) >= 3:
            # Back-project to camera frame
            x_p = (u_p - cx) * z_p / fx
            y_p = (v_p - cy) * z_p / fy
            pts = np.column_stack((x_p, y_p, z_p))
            
            # Run a quick and robust RANSAC to fit the plane z = A*x + B*y + C
            best_inliers = []
            max_iterations = 100
            threshold = 0.005 # 5mm threshold
            n_pts = len(pts)
            
            if n_pts >= 3:
                for _ in range(max_iterations):
                    idx = np.random.choice(n_pts, 3, replace=False)
                    p1, p2, p3 = pts[idx]
                    
                    v1 = p2 - p1
                    v2 = p3 - p1
                    normal = np.cross(v1, v2)
                    norm = np.linalg.norm(normal)
                    if norm < 1e-5:
                        continue
                    normal = normal / norm
                    d = -np.dot(normal, p1)
                    
                    distances = np.abs(np.dot(pts, normal) + d)
                    inliers = np.where(distances < threshold)[0]
                    
                    if len(inliers) > len(best_inliers):
                        best_inliers = inliers
                        
                if len(best_inliers) >= 3:
                    inlier_pts = pts[best_inliers]
                    X_mat = np.column_stack((inlier_pts[:, 0], inlier_pts[:, 1], np.ones(len(inlier_pts))))
                    Y_mat = inlier_pts[:, 2]
                    try:
                        beta, _, _, _ = np.linalg.lstsq(X_mat, Y_mat, rcond=None)
                        A, B, C = beta
                        plane_fitted = True
                        self.get_logger().info(
                            f"Fitted 3D plane with RANSAC using {len(best_inliers)}/{n_pts} points: "
                            f"z = {A:.4f}*x + {B:.4f}*y + {C:.4f}"
                        )
                    except Exception as e:
                        self.get_logger().warn(f"Least squares fit failed: {e}")

        if not plane_fitted:
            A, B = 0.0, 0.0
            if len(z_p) > 0:
                C = float(np.median(z_p))
                self.get_logger().warn(f"Plane fitting failed/skipped. Using median depth fallback: C = {C:.4f} m")
            else:
                C = depth_at_nearest(u_center, v_center)
                self.get_logger().warn(f"No points in annulus. Using depth_at_nearest fallback: C = {C:.4f} m")

        # Function to find the intersection of the ray at pixel (u, v) with the plane z = A*x + B*y + C
        def get_z_from_plane(u, v):
            denom = 1.0 - A * (u - cx) / fx - B * (v - cy) / fy
            if abs(denom) < 0.1:
                return C
            return C / denom

        # Check if C (plane depth parameter) is valid
        if not np.isfinite(C) or C <= 0.05:
            self.get_logger().error("No valid depth plane parameters found.")
            return

        try:
            transform = self.tf_buffer.lookup_transform(
                "base_link",
                'camera_left_color_optical_frame',
                rclpy.time.Time()
            )
            height_row = self._build_height_row(transform)

            # Middle-circle center 3D (yaw reference) from the 3D plane intersection.
            z_center = get_z_from_plane(u_center, v_center)
            z_center_orig = depth_at_nearest(u_center, v_center)
            diff_center_str = f"{z_center - z_center_orig:+.4f} m" if np.isfinite(z_center_orig) else "N/A"
            orig_center_str = f"{z_center_orig:.4f} m" if np.isfinite(z_center_orig) else "NaN"
            self.get_logger().info(
                f"Center Depth Comparison: Original (per-pixel) = {orig_center_str}, "
                f"After (3D plane) = {z_center:.4f} m (diff = {diff_center_str})"
            )

            center_cam = PointStamped()
            center_cam.header.frame_id = 'camera_left_color_optical_frame'
            center_cam.header.stamp = depth_msg.header.stamp
            center_cam.point.x = (u_center - cx) * z_center / fx
            center_cam.point.y = (v_center - cy) * z_center / fy
            center_cam.point.z = z_center
            center_base = do_transform_point(center_cam, transform)
            x_base = center_base.point.x
            y_base = center_base.point.y
            z_base = center_base.point.z

            # Look up left end effector pose
            left_ee_pos = None
            try:
                ee_transform = self.tf_buffer.lookup_transform(
                    'base_link',
                    'end_effector_l_link',
                    rclpy.time.Time()
                )
                left_ee_pos = ee_transform.transform.translation
            except Exception as e:
                self.get_logger().warn(f"Could not look up left end effector transform: {e}")

            # Store the computed result for overlay and command execution
            self.wrist_bbox_result = {
                'x': x_base,
                'y': y_base,
                'z': z_base,
                'roi': (x, y, w, h),
                'outer_circle': outer_c,
                'inner_circle': inner_c,
                'r_inner_meters': (inner_c[2] * scale_u) * z_center / fx if inner_c is not None else 0.0,
                'r_outer_meters': (outer_c[2] * scale_u) * z_center / fx if outer_c is not None else 0.0
            }
            
            if left_ee_pos is not None:
                self.wrist_bbox_result['curr_x'] = left_ee_pos.x
                self.wrist_bbox_result['curr_y'] = left_ee_pos.y
                self.wrist_bbox_result['curr_z'] = left_ee_pos.z
                
                # Calculate closest point on middle circle
                if mrad is not None:
                    try:
                        # --- Choose target: middle-circle point most repelled from nearby structures ---
                        sel = self._select_repulsion_target(
                            depth_m, (u_center, v_center), mrad_d, orad_d,
                            fx, fy, cx, cy, height_row
                        )
                        if sel is None:
                            self.get_logger().warn("No valid repulsion candidate found; falling back to circle center.")
                            u_target_d, v_target_d = float(u_center), float(v_center)
                        else:
                            u_target_d, v_target_d = sel

                        # Target Z = 3D plane intersection at the chosen pixel.
                        z_target = get_z_from_plane(u_target_d, v_target_d)
                        z_target_orig = depth_at_nearest(u_target_d, v_target_d)
                        diff_target_str = f"{z_target - z_target_orig:+.4f} m" if np.isfinite(z_target_orig) else "N/A"
                        orig_target_str = f"{z_target_orig:.4f} m" if np.isfinite(z_target_orig) else "NaN"
                        self.get_logger().info(
                            f"Target Depth Comparison: Original (per-pixel) = {orig_target_str}, "
                            f"After (3D plane) = {z_target:.4f} m (diff = {diff_target_str})"
                        )

                        # Enforce that the center depth (z_center) is never smaller (higher/closer to camera)
                        # than the target depth (z_target), since the center is a hole.
                        if z_center < z_target:
                            self.get_logger().info(
                                f"Enforcing z_center >= z_target: Correcting center depth from {z_center:.4f} m "
                                f"to target depth {z_target:.4f} m."
                            )
                            z_center = z_target
                            
                            # Re-project center to base frame with corrected z_center
                            center_cam = PointStamped()
                            center_cam.header.frame_id = 'camera_left_color_optical_frame'
                            center_cam.header.stamp = depth_msg.header.stamp
                            center_cam.point.x = (u_center - cx) * z_center / fx
                            center_cam.point.y = (v_center - cy) * z_center / fy
                            center_cam.point.z = z_center
                            center_base = do_transform_point(center_cam, transform)
                            x_base = center_base.point.x
                            y_base = center_base.point.y
                            z_base = center_base.point.z
                            
                            # Update wrist_bbox_result values
                            self.wrist_bbox_result['x'] = x_base
                            self.wrist_bbox_result['y'] = y_base
                            self.wrist_bbox_result['z'] = z_base

                        target_cam = PointStamped()
                        target_cam.header.frame_id = 'camera_left_color_optical_frame'
                        target_cam.header.stamp = depth_msg.header.stamp
                        target_cam.point.x = (u_target_d - cx) * z_target / fx
                        target_cam.point.y = (v_target_d - cy) * z_target / fy
                        target_cam.point.z = z_target
                        target_base = do_transform_point(target_cam, transform)
                        p_closest_x = target_base.point.x
                        p_closest_y = target_base.point.y
                        p_closest_z = target_base.point.z

                        # Chosen target back in color-image pixels (for the overlay)
                        u_closest = u_target_d / scale_u
                        v_closest = v_target_d / scale_v

                        # Project end effector and closest point to 2D pixels for plotting
                        transform_base_to_cam = self.tf_buffer.lookup_transform(
                            'camera_left_color_optical_frame',
                            'base_link',
                            rclpy.time.Time()
                        )
                        point_ee_base = PointStamped()
                        point_ee_base.header.frame_id = 'base_link'
                        point_ee_base.header.stamp = depth_msg.header.stamp
                        point_ee_base.point.x = left_ee_pos.x
                        point_ee_base.point.y = left_ee_pos.y
                        point_ee_base.point.z = left_ee_pos.z
                        point_ee_cam = do_transform_point(point_ee_base, transform_base_to_cam)
                        
                        u_ee = (fx * point_ee_cam.point.x / point_ee_cam.point.z + cx) / scale_u
                        v_ee = (fy * point_ee_cam.point.y / point_ee_cam.point.z + cy) / scale_v

                        # --- Target gripper ORIENTATION glyph ---
                        # Reproduce the yaw that go_to_wrist_target() will command: align the
                        # gripper closing line (local Y of end_effector_l_link) with the radial
                        # line from the ring center to the closest point, then project a small
                        # gripper glyph (jaw line + heading stub) at the target into the image.
                        c_center_x = x_base
                        c_center_y = y_base
                        radial_angle = np.arctan2(p_closest_y - c_center_y, p_closest_x - c_center_x)
                        radial_deg = np.degrees(radial_angle)
                        
                        trim_deg = -abs(TARGET_YAW_CW_TRIM_DEG) if -180.0 <= radial_deg <= 0.0 else abs(TARGET_YAW_CW_TRIM_DEG)
                        
                        base_yaw = radial_angle - np.pi / 2.0                          # pure radial alignment (no trim)
                        target_yaw = base_yaw - np.radians(trim_deg)     # commanded pose (radial + trim)

                        # CW trim pivots the WHOLE grasp pose about the ring CENTER (not about the
                        # grasp point): rotate the closest rim point about the center by the trim
                        # angle so the grasp point slides around the rim while the jaw stays radial.
                        trim = np.radians(trim_deg)
                        ct, st = np.cos(-trim), np.sin(-trim)   # negative = clockwise about base Z
                        dxc = p_closest_x - c_center_x
                        dyc = p_closest_y - c_center_y
                        grasp_x = c_center_x + (ct * dxc - st * dyc)
                        grasp_y = c_center_y + (st * dxc + ct * dyc)
                        grasp_z = p_closest_z  # initial estimate before plane correction

                        # Re-derive grasp XYZ from the fitted 3D plane to account for
                        # surface tilt at the rotated angular position on the rim.
                        # Without this, a 12° rotation on a tilted surface can shift Z
                        # by several mm — enough to miss the grasp.
                        try:
                            grasp_approx = PointStamped()
                            grasp_approx.header.frame_id = 'base_link'
                            grasp_approx.header.stamp = depth_msg.header.stamp
                            grasp_approx.point.x = float(grasp_x)
                            grasp_approx.point.y = float(grasp_y)
                            grasp_approx.point.z = float(grasp_z)
                            grasp_in_cam = do_transform_point(grasp_approx, transform_base_to_cam)

                            if grasp_in_cam.point.z > 0.01:
                                u_g = fx * grasp_in_cam.point.x / grasp_in_cam.point.z + cx
                                v_g = fy * grasp_in_cam.point.y / grasp_in_cam.point.z + cy
                                z_g_plane = get_z_from_plane(u_g, v_g)

                                # Re-project with plane-corrected depth and transform to base_link
                                corrected_cam = PointStamped()
                                corrected_cam.header.frame_id = 'camera_left_color_optical_frame'
                                corrected_cam.header.stamp = depth_msg.header.stamp
                                corrected_cam.point.x = (u_g - cx) * z_g_plane / fx
                                corrected_cam.point.y = (v_g - cy) * z_g_plane / fy
                                corrected_cam.point.z = z_g_plane
                                corrected_base = do_transform_point(corrected_cam, transform)

                                old_x, old_y, old_z = grasp_x, grasp_y, grasp_z
                                grasp_x = corrected_base.point.x
                                grasp_y = corrected_base.point.y
                                grasp_z = corrected_base.point.z
                                self.get_logger().info(
                                    f"Grasp point plane-corrected after {trim_deg:.1f}° trim: "
                                    f"dX={grasp_x - old_x:+.4f}, dY={grasp_y - old_y:+.4f}, "
                                    f"dZ={grasp_z - old_z:+.4f} m"
                                )
                        except Exception as e_corr:
                            self.get_logger().warn(f"Could not plane-correct grasp point: {e_corr}")

                        JAW_HALF = 0.045     # half jaw width (m) along closing axis, display only
                        HEADING_LEN = 0.04   # heading stub length (m) along local X, display only
                        FINGER_DZ = -0.0055  # fingertip midpoint sits ~5.5mm beyond end_effector

                        def _base_to_uv(bx, by, bz):
                            pt = PointStamped()
                            pt.header.frame_id = 'base_link'
                            pt.header.stamp = depth_msg.header.stamp
                            pt.point.x = float(bx)
                            pt.point.y = float(by)
                            pt.point.z = float(bz)
                            pc = do_transform_point(pt, transform_base_to_cam)
                            if pc.point.z <= 1e-6:
                                return None
                            return (
                                int(round((fx * pc.point.x / pc.point.z + cx) / scale_u)),
                                int(round((fy * pc.point.y / pc.point.z + cy) / scale_v)),
                            )

                        def _glyph(ax, ay, az, yaw):
                            # Rotate the gripper-local offsets by `yaw` about base Z, anchored at
                            # (ax, ay, az), and project to pixels.
                            cos_y = np.cos(yaw)
                            sin_y = np.sin(yaw)

                            def _pt(lx, ly, lz):
                                bx = ax + (cos_y * lx - sin_y * ly)
                                by = ay + (sin_y * lx + cos_y * ly)
                                bz = az + lz
                                return _base_to_uv(bx, by, bz)

                            return {
                                'center': _pt(0.0, 0.0, FINGER_DZ),
                                'jaw_a': _pt(0.0, +JAW_HALF, FINGER_DZ),
                                'jaw_b': _pt(0.0, -JAW_HALF, FINGER_DZ),
                                'heading': _pt(HEADING_LEN, 0.0, FINGER_DZ),
                            }

                        # base glyph stays at the closest rim point; trim glyph moves to the
                        # grasp point (rim point rotated about the ring center by the CW trim).
                        glyph_base = _glyph(p_closest_x, p_closest_y, p_closest_z, base_yaw)
                        glyph_trim = _glyph(grasp_x, grasp_y, grasp_z, target_yaw)

                        # Print result
                        closest_pt_dict = {
                            'closest_point_on_middle_circle_base_link': {
                                'x': p_closest_x,
                                'y': p_closest_y,
                                'z': p_closest_z
                            },
                            'current_left_end_effector': {
                                'x': left_ee_pos.x,
                                'y': left_ee_pos.y,
                                'z': left_ee_pos.z
                            },
                            'middle_circle_center_base_link': {
                                'x': x_base,
                                'y': y_base,
                                'z': z_base
                            },
                            'middle_circle_radius_meters': mrad * z_center / fx
                        }
                        print("Closest point calculations:")
                        print(closest_pt_dict)
                        
                        # Store in wrist_bbox_result
                        self.wrist_bbox_result.update({
                            'closest_x': p_closest_x,
                            'closest_y': p_closest_y,
                            'closest_z': p_closest_z,
                            'u_ee': u_ee,
                            'v_ee': v_ee,
                            'u_closest': u_closest,
                            'v_closest': v_closest,
                            'target_yaw': target_yaw,
                            'base_yaw': base_yaw,
                            'glyph_base': glyph_base,
                            'glyph_trim': glyph_trim,
                            'grasp_x': grasp_x,
                            'grasp_y': grasp_y,
                            'grasp_z': grasp_z,
                            'trim_deg': trim_deg,
                        })
                    except Exception as ex_calc:
                        self.get_logger().error(f"Error calculating closest point on middle circle: {ex_calc}")

            del depth_m  # release the per-pixel depth map; only needed for target computation
            
            self.get_logger().info(
                f"\n=================================================="
                f"\nCurrent Left End Effector Pose (base_link):"
                f"\n  X={left_ee_pos.x:.4f}, Y={left_ee_pos.y:.4f}, Z={left_ee_pos.z:.4f} meters"
                f"\n--------------------------------------------------"
                f"\nTarget 3D Position from wrist (base_link, Z + 25cm offset):"
                f"\n  X={x_base:.4f}, Y={y_base:.4f}, Z={z_base:.4f} + 0.2500 = {z_base + 0.25:.4f} meters"
                f"\n=================================================="
            )
            self.save_next_frame = True
        except Exception as e:
            self.get_logger().error(f"Failed to transform wrist point to base_link: {e}")

    def control_gripper_via_trajectory(self, position, duration_sec=0, duration_nanosec=500_000_000):
        """Publishes a JointTrajectory command to set the gripper joint position directly."""
        traj = JointTrajectory()
        traj.joint_names = ['gripper_l_joint1']

        point = JointTrajectoryPoint()
        point.positions = [position]
        point.time_from_start.sec = duration_sec
        point.time_from_start.nanosec = duration_nanosec
        traj.points.append(point)
        self.joint_traj_pub.publish(traj)

    def control_gripper_via_movel(self, position):
        """Sends a MoveL command to hold the current wrist pose while setting the gripper to a new position."""
        try:
            # Look up current wrist pose (arm_l_link7) to avoid frame mismatch/twitching
            wrist_tf = self.tf_buffer.lookup_transform('base_link', 'arm_l_link7', rclpy.time.Time())
            curr_x = wrist_tf.transform.translation.x
            curr_y = wrist_tf.transform.translation.y
            curr_z = wrist_tf.transform.translation.z
            curr_ox = wrist_tf.transform.rotation.x
            curr_oy = wrist_tf.transform.rotation.y
            curr_oz = wrist_tf.transform.rotation.z
            curr_ow = wrist_tf.transform.rotation.w

            goal = MoveL()
            goal.pose.header.frame_id = 'base_link'
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            goal.pose.pose.position.x = curr_x
            goal.pose.pose.position.y = curr_y
            goal.pose.pose.position.z = curr_z
            goal.pose.pose.orientation.x = curr_ox
            goal.pose.pose.orientation.y = curr_oy
            goal.pose.pose.orientation.z = curr_oz
            goal.pose.pose.orientation.w = curr_ow
            goal.time_from_start.sec = 1
            goal.time_from_start.nanosec = 0
            goal.gripper_position = position
            
            self.publish_movel(goal)
            self.get_logger().info(f"Published MoveL command to set gripper position to {position}.")
        except Exception as e:
            self.get_logger().error(f"Failed to control gripper via MoveL: {e}")

    def move_z_down_1cm_slowly(self):
        """Moves the end effector down by 1cm slowly (over 3 seconds)."""
        try:
            # Look up current wrist pose (arm_l_link7) to avoid frame mismatch/twitching
            wrist_tf = self.tf_buffer.lookup_transform('base_link', 'arm_l_link7', rclpy.time.Time())
            curr_x = wrist_tf.transform.translation.x
            curr_y = wrist_tf.transform.translation.y
            curr_z = wrist_tf.transform.translation.z
            curr_ox = wrist_tf.transform.rotation.x
            curr_oy = wrist_tf.transform.rotation.y
            curr_oz = wrist_tf.transform.rotation.z
            curr_ow = wrist_tf.transform.rotation.w

            new_z_wrist = curr_z - 0.01

            goal = MoveL()
            goal.pose.header.frame_id = 'base_link'
            goal.pose.header.stamp = self.get_clock().now().to_msg()
            goal.pose.pose.position.x = curr_x
            goal.pose.pose.position.y = curr_y
            goal.pose.pose.position.z = new_z_wrist
            goal.pose.pose.orientation.x = curr_ox
            goal.pose.pose.orientation.y = curr_oy
            goal.pose.pose.orientation.z = curr_oz
            goal.pose.pose.orientation.w = curr_ow
            
            goal.time_from_start.sec = 3
            goal.time_from_start.nanosec = 0
            goal.gripper_position = -1.0  # no gripper change
            
            self.publish_movel(goal)
            self.get_logger().info(f"Moving Z down 1cm slowly: Wrist Z={new_z_wrist:.4f} m over 3s.")
            self.current_target_z = new_z_wrist - 0.2146
        except Exception as e:
            self.get_logger().error(f"Failed to move Z down: {e}")

    def go_to_wrist_target(self):
        if hasattr(self, 'movement_in_progress') and self.movement_in_progress:
            self.get_logger().warn("A movement is already in progress. Please wait until it completes.")
            return

        if self.wrist_bbox_result is None:
            self.get_logger().error("No target computed yet. Press 'b' to draw a bounding box first.")
            return

        # Move to the trimmed grasp pose if available, otherwise fallback to circle center.
        # grasp_* and target_yaw were computed in process_wrist_bbox by rotating the closest
        # rim point about the ring CENTER by the CW trim, so the command matches the orange
        # glyph exactly (jaw stays radial; the grasp point slides around the rim).
        if self.wrist_bbox_result.get('grasp_x') is not None:
            x_target = self.wrist_bbox_result['grasp_x']
            y_target = self.wrist_bbox_result['grasp_y']
            z_final = self.wrist_bbox_result['grasp_z'] - 0.01
            yaw = self.wrist_bbox_result['target_yaw']
            z_original = z_final
            trim_deg = self.wrist_bbox_result.get('trim_deg', TARGET_YAW_CW_TRIM_DEG)
            self.get_logger().info(
                f"Targeting grasp point (closest rim point rotated {abs(trim_deg):.0f} deg {'CCW' if trim_deg < 0 else 'CW'} about ring center)."
            )
        else:
            x_target = self.wrist_bbox_result['x']
            y_target = self.wrist_bbox_result['y']
            z_final = self.wrist_bbox_result['z']
            self.get_logger().warn("Closest point not available, targeting circle center.")
            z_original = self.wrist_bbox_result['z']
            yaw = 0.0

        # Cancel any active verification/movement timers
        if hasattr(self, 'verification_timer') and self.verification_timer is not None:
            self.verification_timer.cancel()
            self.verification_timer = None
        if hasattr(self, 'step2_timer') and self.step2_timer is not None:
            self.step2_timer.cancel()
            self.step2_timer = None
        if hasattr(self, 'descent_timer') and self.descent_timer is not None:
            self.descent_timer.cancel()
            self.descent_timer = None

        # Start thread for combined movement
        threading.Thread(
            target=self.execute_movement_thread,
            args=(x_target, y_target, z_final, yaw, z_original),
            daemon=True
        ).start()

    def execute_movement_thread(self, x_target, y_target, z_final, yaw, z_original):
        self.movement_in_progress = True
        try:
            # Get current EE and Wrist poses
            try:
                ee_tf = self.tf_buffer.lookup_transform('base_link', 'end_effector_l_link', rclpy.time.Time())
                curr_x = ee_tf.transform.translation.x
                curr_y = ee_tf.transform.translation.y
                curr_z = ee_tf.transform.translation.z
                
                wrist_tf = self.tf_buffer.lookup_transform('base_link', 'arm_l_link7', rclpy.time.Time())
                curr_wrist_x = wrist_tf.transform.translation.x
                curr_wrist_y = wrist_tf.transform.translation.y
                curr_wrist_z = wrist_tf.transform.translation.z
            except Exception as e:
                self.get_logger().error(f"Could not get initial poses: {e}")
                return

            # Print target details for reference (no prompt)
            self.get_logger().info(
                f"\n=================================================="
                f"\nExecuting MoveL command (Automated 2-Step, 15s total):"
                f"\n  Target X:   {x_target:.4f} meters"
                f"\n  Target Y:   {y_target:.4f} meters"
                f"\n  Target Z:   {z_final:.4f} meters"
                f"\n  Target Yaw: {np.degrees(yaw):.2f} degrees ({yaw:.4f} rad)"
                f"\n=================================================="
            )

            # Clear the bounding box and Hough circle results to give a clear view during/after movement
            self.wrist_bbox_result = None
            self.detected_hole_circle = None

            # Target orientation for both Step 1 and Step 2
            qx = 0.0
            qy = 0.0
            qz = float(np.sin(yaw / 2.0))
            qw = float(np.cos(yaw / 2.0))

            # --- STEP 1: Rotate to target orientation while shifting to the robot's left ---
            # The QP/IK cannot descend straight down to the target, so first detour 10cm to the
            # robot's left (+Y in base_link) during the rotation. This changes the arm
            # configuration so Step 2 can then reach the original XYZ target.
            LEFT_SHIFT = 0.07  # +Y in base_link (robot's left)
            goal_step1 = MoveL()
            goal_step1.pose.header.frame_id = 'base_link'
            goal_step1.pose.header.stamp = self.get_clock().now().to_msg()

            goal_step1.pose.pose.position.x = curr_wrist_x
            goal_step1.pose.pose.position.y = curr_wrist_y + LEFT_SHIFT
            goal_step1.pose.pose.position.z = curr_wrist_z

            goal_step1.pose.pose.orientation.x = qx
            goal_step1.pose.pose.orientation.y = qy
            goal_step1.pose.pose.orientation.z = qz
            goal_step1.pose.pose.orientation.w = qw

            goal_step1.time_from_start.sec = 7
            goal_step1.time_from_start.nanosec = 0
            goal_step1.gripper_position = -1.0  # no gripper change

            self.get_logger().info(
                f"Executing Step 1/2 (Rotation + Left shift {LEFT_SHIFT*100:.0f}cm): "
                f"Rotating end effector and shifting to robot's left at elevated Z={curr_z + 0.05:.4f} (5s)."
            )
            self.publish_movel(goal_step1)
            self.wait_with_progress(7.2, curr_x, curr_y + LEFT_SHIFT, curr_z)

            # After rotation, look up the offset of EE relative to Wrist flange at target orientation
            try:
                ee_tf = self.tf_buffer.lookup_transform('base_link', 'end_effector_l_link', rclpy.time.Time())
                wrist_tf = self.tf_buffer.lookup_transform('base_link', 'arm_l_link7', rclpy.time.Time())
                offset_x = ee_tf.transform.translation.x - wrist_tf.transform.translation.x
                offset_y = ee_tf.transform.translation.y - wrist_tf.transform.translation.y
                offset_z = ee_tf.transform.translation.z - wrist_tf.transform.translation.z
                self.get_logger().info(f"EE-to-Wrist offsets at target yaw: dx={offset_x:.4f}, dy={offset_y:.4f}, dz={offset_z:.4f}")
            except Exception as e:
                self.get_logger().error(f"Could not compute EE-to-wrist offset: {e}")
                offset_x = 0.0
                offset_y = 0.0
                offset_z = -0.2146

            # --- STEP 2: Translate and descend to target (X, Y, Z) keeping target orientation ---
            # Offset the wrist target to position the end effector at the target (x_target, y_target, z_final)
            goal_step2 = MoveL()
            goal_step2.pose.header.frame_id = 'base_link'
            goal_step2.pose.header.stamp = self.get_clock().now().to_msg()
            
            goal_step2.pose.pose.position.x = x_target - offset_x
            goal_step2.pose.pose.position.y = y_target - offset_y
            goal_step2.pose.pose.position.z = z_final - offset_z

            goal_step2.pose.pose.orientation.x = qx
            goal_step2.pose.pose.orientation.y = qy
            goal_step2.pose.pose.orientation.z = qz
            goal_step2.pose.pose.orientation.w = qw

            goal_step2.time_from_start.sec = 15
            goal_step2.time_from_start.nanosec = 0
            goal_step2.gripper_position = -1.0  # no gripper change 

            self.get_logger().info(
                f"Executing Step 2/2 (Translation + Descent): Moving end effector to X={x_target:.4f}, Y={y_target:.4f}, Z={z_final:.4f} (15s)."
            )
            self.publish_movel(goal_step2)
            self.wait_with_progress(15.5, x_target, y_target, z_final)

            # Update current target positions for manual Z adjustments if needed
            self.current_target_x = x_target
            self.current_target_y = y_target
            self.current_target_z = z_final

            # Print final verification
            try:
                ee_tf = self.tf_buffer.lookup_transform('base_link', 'end_effector_l_link', rclpy.time.Time())
                cx = ee_tf.transform.translation.x
                cy = ee_tf.transform.translation.y
                cz = ee_tf.transform.translation.z

                # Retrieve actual wrist flange position
                wrist_tf = self.tf_buffer.lookup_transform('base_link', 'arm_l_link7', rclpy.time.Time())
                wx = wrist_tf.transform.translation.x
                wy = wrist_tf.transform.translation.y
                wz = wrist_tf.transform.translation.z

                x_wrist_target = x_target - offset_x
                y_wrist_target = y_target - offset_y
                z_wrist_target = z_final - offset_z

                err_x = cx - x_target
                err_y = cy - y_target
                err_z = cz - z_final
                dist_err = np.sqrt(err_x**2 + err_y**2 + err_z**2)
                self.get_logger().info(
                    f"\n=================================================="
                    f"\nMovement Completed! Final Pose (base_link):"
                    f"\n  Actual Tip (end_effector_l_link):"
                    f"\n    X={cx:.4f}, Y={cy:.4f}, Z={cz:.4f} meters"
                    f"\n  Actual Wrist (arm_l_link7):"
                    f"\n    X={wx:.4f}, Y={wy:.4f}, Z={wz:.4f} meters"
                    f"\n  Expected Target (End Effector):"
                    f"\n    X={x_target:.4f}, Y={y_target:.4f}, Z={z_final:.4f} meters"
                    f"\n  Expected Target (Wrist):"
                    f"\n    X={x_wrist_target:.4f}, Y={y_wrist_target:.4f}, Z={z_wrist_target:.4f} meters"
                    f"\n  Tip Error:    X={err_x:.4f}, Y={err_y:.4f}, Z={err_z:.4f} meters"
                    f"\n  Wrist Error:  X={wx - x_wrist_target:.4f}, Y={wy - y_wrist_target:.4f}, Z={wz - z_wrist_target:.4f} meters"
                    f"\n  Euclidean Distance Error (Tip): {dist_err:.4f} meters"
                    f"\n=================================================="
                )
            except Exception as e:
                self.get_logger().warn(f"Could not lookup transform at movement completion: {e}")

            # Trigger frame save before gripper closes
            self.save_before_gripper = True
            time.sleep(0.1)

            # Close gripper using the same sustained publish style as startup (now at 50 Hz).
            self.get_logger().info("Closing gripper...")
            start_time = time.time()
            while time.time() - start_time < GRIPPER_CLOSE_TIMEOUT_S:
                self.control_gripper_via_trajectory(1.1)
                time.sleep(0.02)
            self.get_logger().info("Gripper close complete.")

            # --- STEP 3: Pick the object up 30cm high keeping gripper closed ---
            self.get_logger().info("Picking the object up 30cm high...")
            try:
                # Look up current wrist pose (arm_l_link7) to avoid frame mismatch/twitching
                wrist_tf = self.tf_buffer.lookup_transform('base_link', 'arm_l_link7', rclpy.time.Time())
                curr_wrist_x = wrist_tf.transform.translation.x
                curr_wrist_y = wrist_tf.transform.translation.y
                curr_wrist_z = wrist_tf.transform.translation.z
                curr_wrist_ox = wrist_tf.transform.rotation.x
                curr_wrist_oy = wrist_tf.transform.rotation.y
                curr_wrist_oz = wrist_tf.transform.rotation.z
                curr_wrist_ow = wrist_tf.transform.rotation.w
            except Exception as e:
                self.get_logger().error(f"Could not look up current wrist transform for picking up: {e}")
                # Fallback to target values from step 2
                curr_wrist_x = x_target - offset_x
                curr_wrist_y = y_target - offset_y
                curr_wrist_z = z_final - offset_z - 0.01
                curr_wrist_ox = qx
                curr_wrist_oy = qy
                curr_wrist_oz = qz
                curr_wrist_ow = qw

            lift_z = curr_wrist_z + 0.30

            goal_lift = MoveL()
            goal_lift.pose.header.frame_id = 'base_link'
            goal_lift.pose.header.stamp = self.get_clock().now().to_msg()
            
            goal_lift.pose.pose.position.x = curr_wrist_x
            goal_lift.pose.pose.position.y = curr_wrist_y
            goal_lift.pose.pose.position.z = lift_z

            goal_lift.pose.pose.orientation.x = curr_wrist_ox
            goal_lift.pose.pose.orientation.y = curr_wrist_oy
            goal_lift.pose.pose.orientation.z = curr_wrist_oz
            goal_lift.pose.pose.orientation.w = curr_wrist_ow
            
            goal_lift.time_from_start.sec = 8
            goal_lift.time_from_start.nanosec = 0
            goal_lift.gripper_position = 1.1  # keeping gripper closed

            self.get_logger().info(
                f"Executing lift command: Moving end effector up 30cm. "
                f"Target Wrist Z={lift_z:.4f} m over 8s."
            )
            self.publish_movel(goal_lift)
            
            # EE target coords for tracking progress
            ee_target_x = curr_wrist_x + offset_x
            ee_target_y = curr_wrist_y + offset_y
            ee_target_z = lift_z + offset_z
            self.wait_with_progress(8.5, ee_target_x, ee_target_y, ee_target_z)
            
            # Update target variables for manual adjustments/viewing
            self.current_target_x = ee_target_x
            self.current_target_y = ee_target_y
            self.current_target_z = ee_target_z
            
            self.get_logger().info("Pick up complete.")
        except Exception as e:
            self.get_logger().error(f"Error in execute_movement_thread: {e}\n{traceback.format_exc()}")
        finally:
            self.movement_in_progress = False

    def trigger_pose_verification(self, ex, ey, ez):
        if hasattr(self, 'verification_timer') and self.verification_timer is not None:
            self.verification_timer.cancel()
            self.verification_timer = None
        
        # Look up actual current end effector pose
        try:
            ee_transform = self.tf_buffer.lookup_transform(
                'base_link',
                'end_effector_l_link',
                rclpy.time.Time()
            )
            curr = ee_transform.transform.translation
            self.get_logger().info(
                f"\n=================================================="
                f"\nMovement Completed! Verification Pose (base_link):"
                f"\n  Actual:   X={curr.x:.4f}, Y={curr.y:.4f}, Z={curr.z:.4f} meters"
                f"\n  Expected: X={ex:.4f}, Y={ey:.4f}, Z={ez:.4f} meters"
                f"\n  Error:    X={curr.x - ex:.4f}, Y={curr.y - ey:.4f}, Z={curr.z - ez:.4f} meters"
                f"\n=================================================="
            )
        except Exception as e:
            self.get_logger().warn(f"Could not verify end effector pose: {e}")

    def _decode_depth_to_meters(self, depth_img):
        """Vectorized per-pixel depth decode to meters; invalid -> NaN.

        Mirrors the three encodings the old per-pixel loop handled:
        3-channel BGR-packed mm ((B + G*256)/1000), single-channel uint16 mm,
        or raw float passthrough.
        """
        if depth_img.ndim == 3 and depth_img.shape[2] >= 3:
            b = depth_img[:, :, 0].astype(np.float32)
            g = depth_img[:, :, 1].astype(np.float32)
            z = (b + g * 256.0) / 1000.0
        else:
            arr = depth_img[:, :, 0] if depth_img.ndim == 3 else depth_img
            if depth_img.dtype == np.uint16:
                z = arr.astype(np.float32) / 1000.0
            else:
                z = arr.astype(np.float32)
        return np.where(np.isfinite(z) & (z > 0.05), z, np.nan).astype(np.float32)

    def _build_height_row(self, transform):
        """Third rotation row + Z translation of a camera_optical->base_link transform.

        Lets base_link height be computed per pixel as
        height = r20*x_cam + r21*y_cam + r22*z_cam + tz, avoiding a do_transform_point
        call for every sampled pixel.
        """
        q = transform.transform.rotation
        t = transform.transform.translation
        x, y, z, w = q.x, q.y, q.z, q.w
        r20 = 2.0 * (x * z - w * y)
        r21 = 2.0 * (y * z + w * x)
        r22 = 1.0 - 2.0 * (x * x + y * y)
        return r20, r21, r22, t.z

    def _select_repulsion_target(self, depth_m, center_px, mrad, orad,
                                 fx, fy, cx, cy, height_row, n_samples=N_ANGLES):
        """Pick the middle-circle pixel most repelled from nearby structures just
        outside the outer circle. For each angle the obstacle measure is the mean
        height of the 3 cm radial band minus the grasp point at that angle, so both
        taller structures (walls) and coplanar neighbours (other rings at the same
        height) repel, while open floor that drops away does not. All geometry in
        depth-image pixels. Returns (u, v) or None.
        """
        H, W = depth_m.shape
        r20, r21, r22, tz = height_row
        uc, vc = center_px
        thetas = np.linspace(0.0, 2.0 * np.pi, n_samples, endpoint=False)
        cos_t = np.cos(thetas)
        sin_t = np.sin(thetas)

        u_mid = uc + mrad * cos_t
        v_mid = vc + mrad * sin_t
        u_out = uc + orad * cos_t
        v_out = vc + orad * sin_t

        def height_at(u, v):
            iu = int(round(u))
            iv = int(round(v))
            if iu < 0 or iu >= W or iv < 0 or iv >= H:
                return np.nan
            z = depth_m[iv, iu]
            if not np.isfinite(z):
                return np.nan
            xc = (u - cx) * z / fx
            yc = (v - cy) * z / fy
            return r20 * xc + r21 * yc + r22 * z + tz

        H_theta = np.full(n_samples, -np.inf, dtype=np.float64)
        eligible = np.zeros(n_samples, dtype=bool)
        for j in range(n_samples):
            # Candidate eligibility: the middle pixel itself must have valid depth.
            iu = int(round(u_mid[j]))
            iv = int(round(v_mid[j]))
            if 0 <= iu < W and 0 <= iv < H and np.isfinite(depth_m[iv, iu]):
                eligible[j] = True
            # The outer-pixel depth sets the 3 cm -> pixel scale for the extension.
            iuo = int(round(u_out[j]))
            ivo = int(round(v_out[j]))
            if iuo < 0 or iuo >= W or ivo < 0 or ivo >= H:
                continue
            z_local = depth_m[ivo, iuo]
            if not np.isfinite(z_local) or z_local <= 0.0:
                continue
            n_step = max(1, int(round(EXTENSION_M * fx / z_local)))
            profile = np.array(
                [height_at(u_out[j] + s * cos_t[j], v_out[j] + s * sin_t[j])
                 for s in range(n_step + 1)],
                dtype=np.float64
            )
            valid = profile[np.isfinite(profile)]
            h_mid = height_at(u_mid[j], v_mid[j])
            if valid.size == 0 or not np.isfinite(h_mid):
                continue
            # Ignore the robot's own gripper: it hangs just under the wrist camera,
            # so it reads far ABOVE the grasp point. Drop band samples more than
            # GRIPPER_IGNORE_ABOVE above the grasp point so the gripper does not repel
            # (real workspace obstacles like walls sit only a few cm above the plane).
            valid = valid[valid - h_mid <= GRIPPER_IGNORE_ABOVE]
            if valid.size == 0:
                continue
            # Per-angle mean height difference of the 3 cm band relative to THIS
            # angle's grasp point (the middle-circle pixel). Local reference, so it
            # works regardless of the absolute grasp-plane height:
            #   < 0  band drops away to the floor      -> open
            #   ~ 0  band stays level with the rim      -> coplanar neighbour (blocked)
            #   > 0  band rises above the rim           -> tall structure / wall
            # This catches coplanar neighbours that a height-vs-global-plane test
            # (which only sees structures TALLER than the plane) cannot.
            H_theta[j] = float(np.mean(valid) - h_mid)

        if not eligible.any():
            return None

        # Obstacle weight: a band level with (or above) the grasp point repels; a
        # drop of more than HEIGHT_DEADBAND below it is open free space.
        weight = np.maximum(0.0, H_theta + HEIGHT_DEADBAND)
        weight[~np.isfinite(weight)] = 0.0

        if weight.sum() <= 0.0:
            # Flat/open scene: no repulsion -> first eligible candidate.
            return (u_mid[int(np.argmax(eligible))], v_mid[int(np.argmax(eligible))])

        # Arc distance with wraparound so theta=5deg and 355deg are 10deg apart, not 350deg.
        dtheta = thetas[:, None] - thetas[None, :]
        ang = np.abs((dtheta + np.pi) % (2.0 * np.pi) - np.pi)
        d2 = ang ** 2
        np.fill_diagonal(d2, np.inf)
        score = (weight[None, :] / d2).sum(axis=1)
        score[~eligible] = np.inf  # never choose a candidate with no depth
        i_star = int(np.argmin(score))
        return (u_mid[i_star], v_mid[i_star])

    def detect_inner_outer_circles(self, roi_img, r_expected_inner, roi_depth=None):
        """Detects the inner circle based on the expected inner radius,
        and geometrically models the outer circle based on physical ratios.
        Uses depth map segmentation if available for high accuracy and robustness.
        """
        try:
            gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # We try different binarization methods to find candidates:
            # 1. Otsu thresholding
            # 2. Adaptive thresholding (handles lighting gradients well)
            # 3. HSV gray range segmentation
            # 4. Aligned depth map thresholding (if available)
            
            methods = []
            
            # Method 1: Otsu
            _, thresh_otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            methods.append(thresh_otsu)
            methods.append(cv2.bitwise_not(thresh_otsu))
            
            # Method 2: Adaptive Gaussian Thresholding
            thresh_adaptive = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, 11, 2
            )
            methods.append(thresh_adaptive)
            methods.append(cv2.bitwise_not(thresh_adaptive))
            
            # Method 3: HSV gray segmentation
            hsv = cv2.cvtColor(roi_img, cv2.COLOR_BGR2HSV)
            lower_gray = np.array([0, 0, 40])
            upper_gray = np.array([180, 75, 230])
            mask_gray = cv2.inRange(hsv, lower_gray, upper_gray)
            methods.append(mask_gray)

            # Method 4: Aligned depth map thresholding
            if roi_depth is not None:
                valid_depths = roi_depth[np.isfinite(roi_depth)]
                # Filter out values too close to the camera (e.g. gripper tips < 0.22m)
                valid_depths = valid_depths[valid_depths >= 0.22]
                if len(valid_depths) > 0:
                    # Robust minimum (5th percentile) to find the ring top surface
                    z_min = np.percentile(valid_depths, 5)
                    # The ring top surface is typically within a 2 cm thickness band
                    mask_ring = (roi_depth >= z_min) & (roi_depth <= z_min + 0.02)
                    mask_depth = (mask_ring * 255).astype(np.uint8)
                    methods.append(mask_depth)
                    methods.append(cv2.bitwise_not(mask_depth))
                    self.get_logger().info(f"Depth-based circle detection mask added (z_min={z_min:.4f}m)")

            candidates = []
            for mask in methods:
                # Morphological clean up
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                mask_cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                mask_cleaned = cv2.morphologyEx(mask_cleaned, cv2.MORPH_OPEN, kernel)
                
                contours, _ = cv2.findContours(mask_cleaned, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                
                for c in contours:
                    area = cv2.contourArea(c)
                    if area < 30:
                        continue
                    perimeter = cv2.arcLength(c, True)
                    if perimeter == 0:
                        continue
                    circularity = 4 * np.pi * area / (perimeter ** 2)
                    if circularity > 0.35: # Broad circularity to allow slightly deformed shapes
                        if len(c) >= 5:
                            # Use least-squares ellipse fitting (incircle) for robustness to noise
                            (cx, cy), (d1, d2), angle = cv2.fitEllipse(c)
                            r = min(d1, d2) / 2.0
                        else:
                            # Fallback to bounding box incircle
                            bx, by, bw, bh = cv2.boundingRect(c)
                            cx = bx + bw / 2.0
                            cy = by + bh / 2.0
                            r = min(bw, bh) / 2.0
                        
                        # Avoid duplicates
                        duplicate = False
                        for cand in candidates:
                            dist = np.sqrt((cand['center'][0] - cx)**2 + (cand['center'][1] - cy)**2)
                            if dist < 3.0 and abs(cand['radius'] - r) < 3.0:
                                duplicate = True
                                break
                        if not duplicate:
                            candidates.append({
                                'center': (cx, cy),
                                'radius': r,
                                'area': area
                            })
            
            r_expected_outer = r_expected_inner * 2.2

            # Find the best inner candidate (within 35% of expected inner radius)
            best_inner_cand = None
            min_inner_diff = float('inf')
            for cand in candidates:
                diff = abs(cand['radius'] - r_expected_inner)
                if diff < r_expected_inner * 0.35:
                    if diff < min_inner_diff:
                        min_inner_diff = diff
                        best_inner_cand = cand
                        
            # Find the best outer candidate (within 35% of expected outer radius)
            best_outer_cand = None
            min_outer_diff = float('inf')
            for cand in candidates:
                diff = abs(cand['radius'] - r_expected_outer)
                if diff < r_expected_outer * 0.35:
                    if diff < min_outer_diff:
                        min_outer_diff = diff
                        best_outer_cand = cand

            # Resolve using detected inner circle if available
            if best_inner_cand is not None:
                cx, cy = best_inner_cand['center']
                r_inner = best_inner_cand['radius']
                if best_outer_cand is not None:
                    ocx, ocy = best_outer_cand['center']
                    r_outer = best_outer_cand['radius']
                    self.get_logger().info(
                        f"Both circles detected: inner center=({cx:.1f}, {cy:.1f}), outer center=({ocx:.1f}, {ocy:.1f}), "
                        f"inner radius={r_inner:.1f} px | outer radius={r_outer:.1f} px."
                    )
                    return (int(ocx), int(ocy), int(r_outer)), (int(cx), int(cy), int(r_inner))
                else:
                    r_outer = r_inner * 2.2
                    self.get_logger().info(
                        f"Inner circle detected: center=({cx:.1f}, {cy:.1f}), radius={r_inner:.1f} px "
                        f"(diff to expected = {r_inner - r_expected_inner:+.1f} px). "
                        f"Modeled outer radius={r_outer:.1f} px."
                    )
                    return (int(cx), int(cy), int(r_outer)), (int(cx), int(cy), int(r_inner))

            # Fallback to using detected outer circle if available
            elif best_outer_cand is not None:
                cx, cy = best_outer_cand['center']
                r_outer = best_outer_cand['radius']
                r_inner = r_outer / 2.2
                self.get_logger().info(
                    f"Outer circle detected (inner was not): center=({cx:.1f}, {cy:.1f}), radius={r_outer:.1f} px "
                    f"(diff to expected = {r_outer - r_expected_outer:+.1f} px). "
                    f"Modeled inner radius={r_inner:.1f} px."
                )
                return (int(cx), int(cy), int(r_outer)), (int(cx), int(cy), int(r_inner))

            # If neither is detected within expected limits, return None, None to trigger manual bbox fallback
            self.get_logger().warn("Neither inner nor outer circle detected within 35% margin of expected sizes. Falling back to manual bounding box.")
            return None, None
        except Exception as e:
            self.get_logger().error(f"Error in robust circle detection: {e}")
            return None, None

def main(args=None):
    rclpy.init(args=args)
    node = ManualBbox3DNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
