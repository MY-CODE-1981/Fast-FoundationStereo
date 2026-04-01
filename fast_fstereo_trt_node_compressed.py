#!/usr/bin/env python
"""
Fast-FoundationStereo TensorRT inference ROS node for real-time stereo depth estimation.
Uses 2-engine TRT architecture (feature_runner + post_runner) with GWC volume intermediate.
Based on foundation_stereo_trt_node_compressed.py, adapted for TrtRunner API.
"""
import sys
import os
import time

# Add fast_foundation_stereo root to path for core/ imports
code_dir = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, code_dir)

# Python 3.12 workarounds for rospy deadlocks:
# 1. configure_logging() calls logging.config.fileConfig() which deadlocks
# 2. RospyLogger.findCaller() walks the call stack calling os.path.normcase()
#    on each frame; combined with torch/_inductor threads this deadlocks
if sys.version_info >= (3, 12):
    import logging
    import rospy.core
    from rosgraph.roslogging import RospyLogger
    rospy.core.configure_logging = lambda node_name, level=None: None
    def _safe_findCaller(self, stack_info=False, stacklevel=1):
        return ("(unknown)", 0, "(unknown)", None)
    RospyLogger.findCaller = _safe_findCaller
    logging.Logger.findCaller = _safe_findCaller

import rospy

from sensor_msgs.msg import Image, CompressedImage, CameraInfo, PointCloud2, PointField
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer

CUPY_AVAILABLE = False
DEVICE = 'cuda'
VGA_SIZE = (640, 510)  # Preserves 1280x1020 aspect ratio (scale=0.5)


class FastFStereoTRTNode:
    """ROS node for Fast-FoundationStereo TensorRT inference."""

    def __init__(self):
        rospy.init_node('fast_fstereo_trt_node')

        # Import heavy ML deps AFTER rospy.init_node() to avoid Python 3.12
        # deadlock: torch/_inductor compile-worker threads conflict with rospy's
        # XMLRPC server if spawned before init_node completes.
        global torch, np, cv2, yaml, OmegaConf, TrtRunner, CUPY_AVAILABLE
        import torch
        import numpy as np
        import cv2
        import yaml
        from omegaconf import OmegaConf
        from core.foundation_stereo import TrtRunner
        try:
            import cupy as cp
            CUPY_AVAILABLE = True
        except ImportError:
            CUPY_AVAILABLE = False

        # Parameters
        self.enable_pointcloud = rospy.get_param('~enable_pointcloud', True)
        self.enable_disparity = rospy.get_param('~enable_disparity', False)
        self.pointcloud_rate = rospy.get_param('~pointcloud_rate', 5)
        self.frame_id = rospy.get_param('~frame_id', 'camera_optical')
        self.frame_skip = rospy.get_param('~frame_skip', 1)
        self.baseline = rospy.get_param('~baseline', 0.05)
        engine_dir = rospy.get_param('~engine_dir')

        # Point cloud filtering parameters
        self.voxel_size = rospy.get_param('~voxel_size', 0.002)
        self.min_depth = rospy.get_param('~min_depth', 0.001)
        self.enable_voxel_filter = rospy.get_param('~enable_voxel_filter', False)
        self.enable_outlier_removal = rospy.get_param('~enable_outlier_removal', True)

        # CuPy GPU acceleration
        self.use_cupy = rospy.get_param('~use_cupy', True) and CUPY_AVAILABLE
        if self.use_cupy:
            rospy.loginfo("CuPy GPU acceleration ENABLED for point cloud generation")
            self._cupy_xx = None
            self._cupy_yy = None
            self._cupy_cached_shape = None
        elif rospy.get_param('~use_cupy', True) and not CUPY_AVAILABLE:
            rospy.logwarn("CuPy requested but not available, falling back to NumPy")

        # Load onnx.yaml config
        onnx_yaml_path = os.path.join(engine_dir, 'onnx.yaml')
        rospy.loginfo(f"Loading config: {onnx_yaml_path}")
        with open(onnx_yaml_path, 'r') as f:
            cfg = yaml.safe_load(f)
        args = OmegaConf.create(cfg)

        # TRT engine paths
        feature_engine_path = os.path.join(engine_dir, 'feature_runner.engine')
        post_engine_path = os.path.join(engine_dir, 'post_runner.engine')

        # Initialize TrtRunner (2-engine architecture)
        rospy.loginfo(f"Loading TRT engines from: {engine_dir}")
        rospy.loginfo(f"  Feature engine: {feature_engine_path}")
        rospy.loginfo(f"  Post engine: {post_engine_path}")
        self.model = TrtRunner(args, feature_engine_path, post_engine_path)
        self.trt_size = (args.image_size[1], args.image_size[0])  # (W, H) for cv2.resize
        self.trt_h = args.image_size[0]
        self.trt_w = args.image_size[1]
        rospy.loginfo(f"TRT engines loaded successfully (size: {self.trt_w}x{self.trt_h})")

        # ROS setup
        self.bridge = CvBridge()
        self.frame_count = 0
        self.last_process_time = time.time()

        # Camera info storage
        self.camera_info = None
        self.fx = None

        # Thread pool for async pointcloud publishing (heavy computation)
        from concurrent.futures import ThreadPoolExecutor
        self.pc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pc")

        # Publishers
        self.depth_pub = rospy.Publisher('stereo/depth_estimation/depth_raw',
                                         Image, queue_size=1)
        self.color_pub = rospy.Publisher('stereo/depth_estimation/color/compressed',
                                         CompressedImage, queue_size=1)

        if self.enable_disparity:
            self.disparity_pub = rospy.Publisher('stereo/depth_estimation/disparity',
                                                 Image, queue_size=1)

        if self.enable_pointcloud:
            self.pc_pub = rospy.Publisher('stereo/depth_estimation/pointcloud',
                                         PointCloud2, queue_size=1)

        # Subscribers for COMPRESSED images
        left_sub = Subscriber('stereo/left/image_rectified/compressed', CompressedImage)
        right_sub = Subscriber('stereo/right/image_rectified/compressed', CompressedImage)
        info_sub = Subscriber('stereo/left/camera_info_rectified', CameraInfo)

        self.sync = ApproximateTimeSynchronizer(
            [left_sub, right_sub, info_sub],
            queue_size=10,
            slop=0.1
        )
        self.sync.registerCallback(self.stereo_callback_compressed)

        rospy.loginfo("Fast-FoundationStereo TRT node (COMPRESSED) initialized")
        rospy.loginfo(f"  Engine dir: {engine_dir}")
        rospy.loginfo(f"  TRT size: {self.trt_w}x{self.trt_h}")
        rospy.loginfo(f"  Output size: {VGA_SIZE[0]}x{VGA_SIZE[1]}")
        rospy.loginfo(f"  Baseline: {self.baseline}m")
        rospy.loginfo(f"  Frame skip: {self.frame_skip}")
        rospy.loginfo(f"  CuPy GPU acceleration: {self.use_cupy}")
        rospy.loginfo("Waiting for compressed stereo images...")

    def stereo_callback_compressed(self, left_msg, right_msg, info_msg):
        """Process compressed stereo pair and publish depth."""
        try:
            # Log first callback
            if self.frame_count == 0:
                rospy.loginfo("First stereo_callback_compressed received!")
                rospy.loginfo(f"   Left compressed: format={left_msg.format}, data_size={len(left_msg.data)} bytes")
                rospy.loginfo(f"   Right compressed: format={right_msg.format}, data_size={len(right_msg.data)} bytes")

            # Frame skip
            if self.frame_count % self.frame_skip != 0:
                self.frame_count += 1
                return

            # Store camera info on first message
            if self.camera_info is None:
                self.camera_info = info_msg
                rospy.loginfo(f"Camera info received: fx={info_msg.K[0]:.1f}, fy={info_msg.K[4]:.1f}, cx={info_msg.K[2]:.1f}, cy={info_msg.K[5]:.1f}")
                P1 = np.array(info_msg.P).reshape(3, 4)
                scale_x = VGA_SIZE[0] / info_msg.width
                self.fx = P1[0, 0] * scale_x
                rospy.loginfo(f"Camera info: fx={self.fx:.2f} (scaled to VGA), baseline={self.baseline}m")

            # Decompress JPEG images
            left_np = np.frombuffer(left_msg.data, np.uint8)
            left_cv = cv2.imdecode(left_np, cv2.IMREAD_COLOR)
            right_np = np.frombuffer(right_msg.data, np.uint8)
            right_cv = cv2.imdecode(right_np, cv2.IMREAD_COLOR)

            if left_cv is None or right_cv is None:
                rospy.logerr("Failed to decompress JPEG images")
                return

            if self.frame_count == 0:
                rospy.loginfo(f"   Decompressed left: {left_cv.shape[1]}x{left_cv.shape[0]}")

            # Resize to TRT size
            left_resized = cv2.resize(left_cv, self.trt_size, interpolation=cv2.INTER_LINEAR)
            right_resized = cv2.resize(right_cv, self.trt_size, interpolation=cv2.INTER_LINEAR)

            # Convert BGR->RGB, create torch tensor [1,3,H,W] float 0-255
            # TrtRunner's forward() calls normalize_image() internally via TRT engines
            left_rgb = cv2.cvtColor(left_resized, cv2.COLOR_BGR2RGB)
            right_rgb = cv2.cvtColor(right_resized, cv2.COLOR_BGR2RGB)

            left_tensor = torch.from_numpy(left_rgb).cuda().float().permute(2, 0, 1).unsqueeze(0)
            right_tensor = torch.from_numpy(right_rgb).cuda().float().permute(2, 0, 1).unsqueeze(0)

            # TRT inference (2-engine: feature -> gwc_volume -> post)
            start_time = time.time()
            with torch.no_grad():
                disp = self.model.forward(left_tensor, right_tensor)
            inference_time = (time.time() - start_time) * 1000

            # Extract disparity: (1,1,H,W) or (1,H,W) -> (H,W)
            disparity = disp.squeeze().cpu().numpy()

            if self.frame_count <= 2 or self.frame_count % 30 == 0:
                rospy.loginfo(f"TRT inference (fast_fstereo): {inference_time:.1f}ms, disparity range: [{np.min(disparity):.2f}, {np.max(disparity):.2f}]")

            # Resize disparity to VGA
            disparity_vga = cv2.resize(disparity, VGA_SIZE, interpolation=cv2.INTER_LINEAR)

            # Scale disparity to account for resolution change
            scale_x = VGA_SIZE[0] / self.trt_w
            disparity_vga = disparity_vga * scale_x

            # Convert disparity to depth (mm): depth = (baseline * fx) / disparity
            depth_mm = np.zeros_like(disparity_vga, dtype=np.uint16)
            valid_mask = disparity_vga > 0
            depth_mm[valid_mask] = ((self.baseline * self.fx) / disparity_vga[valid_mask] * 1000).astype(np.uint16)

            if self.frame_count <= 2 or self.frame_count % 30 == 0:
                valid_depth = depth_mm[depth_mm > 0]
                if len(valid_depth) > 0:
                    rospy.loginfo(f"   Depth: {len(valid_depth)} valid pixels, range: [{np.min(valid_depth)/1000:.3f}, {np.max(valid_depth)/1000:.3f}]m")

            # Prepare messages
            depth_msg = self.bridge.cv2_to_imgmsg(depth_mm, encoding="16UC1")
            depth_msg.header = left_msg.header

            disparity_msg = None
            if self.enable_disparity:
                disparity_msg = self.bridge.cv2_to_imgmsg(disparity_vga.astype(np.float32), encoding="32FC1")
                disparity_msg.header = left_msg.header

            # Color image (VGA, JPEG compressed)
            left_vga = cv2.resize(left_cv, VGA_SIZE, interpolation=cv2.INTER_LINEAR)
            color_msg = CompressedImage()
            color_msg.header = left_msg.header
            color_msg.format = "jpeg"
            color_msg.data = cv2.imencode('.jpg', left_vga, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()

            # Publish depth and color directly (fast, no thread overhead)
            self.depth_pub.publish(depth_msg)
            self.color_pub.publish(color_msg)
            if disparity_msg is not None:
                self.disparity_pub.publish(disparity_msg)

            # Pointcloud at reduced rate (heavy, run in background thread)
            if self.enable_pointcloud and self.frame_count % self.pointcloud_rate == 0:
                self.pc_executor.submit(self._publish_pointcloud,
                                        depth_mm.copy(), left_vga, left_msg.header)

            self.frame_count += 1

            if self.frame_count % 30 == 0:
                elapsed = time.time() - self.last_process_time
                fps = 30.0 / elapsed
                rospy.loginfo(f"Fast-FStereo TRT: {inference_time:.1f}ms, FPS: {fps:.1f}")
                self.last_process_time = time.time()

        except Exception as e:
            rospy.logerr(f"Error in stereo_callback_compressed: {e}")
            import traceback
            traceback.print_exc()

    def _publish_pointcloud(self, depth_mm, color_img, header):
        """Create and publish pointcloud (runs in thread pool)."""
        try:
            pc_msg = self.create_pointcloud(depth_mm, color_img, header)
            if pc_msg:
                self.pc_pub.publish(pc_msg)
                if self.frame_count <= 2 or self.frame_count % 60 == 0:
                    rospy.loginfo(f"Point cloud published: {pc_msg.width} points")
        except Exception as e:
            rospy.logerr(f"Error publishing pointcloud: {e}")
            import traceback
            traceback.print_exc()

    def remove_outliers_fast(self, points, colors, radius=0.015, min_neighbors=6):
        """Grid-based density outlier removal (vectorized)."""
        if len(points) < min_neighbors * 2:
            return points, colors

        grid_size = radius
        grid_coords = np.floor(points / grid_size).astype(np.int32)
        grid_ids = grid_coords[:, 0] * 1000000 + grid_coords[:, 1] * 1000 + grid_coords[:, 2]
        unique_ids, inverse_indices, counts = np.unique(grid_ids, return_inverse=True, return_counts=True)
        point_counts = counts[inverse_indices]
        keep_mask = point_counts >= min_neighbors
        return points[keep_mask], colors[keep_mask]

    def create_pointcloud_cupy(self, depth_mm, color_img, header):
        """Create PointCloud2 using CuPy GPU acceleration."""
        h, w = depth_mm.shape
        K = np.array(self.camera_info.K).reshape(3, 3)

        fx = K[0, 0] * VGA_SIZE[0] / self.camera_info.width
        fy = K[1, 1] * VGA_SIZE[1] / self.camera_info.height
        cx = K[0, 2] * VGA_SIZE[0] / self.camera_info.width
        cy = K[1, 2] * VGA_SIZE[1] / self.camera_info.height

        depth_gpu = cp.asarray(depth_mm.astype(np.float32) / 1000.0)
        color_gpu = cp.asarray(color_img)

        if self._cupy_cached_shape != (h, w):
            self._cupy_xx, self._cupy_yy = cp.meshgrid(cp.arange(w), cp.arange(h))
            self._cupy_cached_shape = (h, w)

        valid_mask = (depth_gpu >= self.min_depth) & (depth_gpu <= 5.0)
        if not cp.any(valid_mask):
            return None

        z = depth_gpu[valid_mask]
        x = (self._cupy_xx[valid_mask] - cx) * z / fx
        y = (self._cupy_yy[valid_mask] - cy) * z / fy

        points_gpu = cp.stack([x, y, z], axis=1).astype(cp.float32)
        colors_gpu = color_gpu[valid_mask]

        if self.enable_voxel_filter and self.voxel_size > 0:
            voxel_indices = cp.floor(points_gpu / self.voxel_size).astype(cp.int32)
            voxel_ids = voxel_indices[:, 0] * 1000000 + voxel_indices[:, 1] * 1000 + voxel_indices[:, 2]
            unique_ids, unique_indices = cp.unique(voxel_ids, return_index=True)
            points_gpu = points_gpu[unique_indices]
            colors_gpu = colors_gpu[unique_indices]

        if self.enable_outlier_removal and points_gpu.shape[0] > 10:
            distances = cp.linalg.norm(points_gpu, axis=1)
            dist_mask = distances < 5.0
            points_gpu = points_gpu[dist_mask]
            colors_gpu = colors_gpu[dist_mask]

            if points_gpu.shape[0] > 10:
                grid_size = self.voxel_size * 3
                grid_coords = cp.floor(points_gpu / grid_size).astype(cp.int32)
                grid_ids = grid_coords[:, 0] * 1000000 + grid_coords[:, 1] * 1000 + grid_coords[:, 2]
                unique_ids, inverse_indices, counts = cp.unique(grid_ids, return_inverse=True, return_counts=True)
                point_counts = counts[inverse_indices]
                keep_mask = point_counts >= 6
                points_gpu = points_gpu[keep_mask]
                colors_gpu = colors_gpu[keep_mask]

        points = cp.asnumpy(points_gpu)
        colors = cp.asnumpy(colors_gpu)

        if len(points) == 0:
            return None

        rgb_packed = (colors[:, 2].astype(np.uint32) << 16) | \
                     (colors[:, 1].astype(np.uint32) << 8) | \
                     colors[:, 0].astype(np.uint32)
        rgb_float = np.frombuffer(rgb_packed.astype(np.uint32).tobytes(), dtype=np.float32)

        xyzrgb = np.column_stack((points, rgb_float.reshape(-1, 1))).astype(np.float32)

        pc_msg = PointCloud2()
        pc_msg.header = header
        if self.frame_id:
            pc_msg.header.frame_id = self.frame_id
        elif not pc_msg.header.frame_id and self.camera_info:
            pc_msg.header.frame_id = self.camera_info.header.frame_id
        pc_msg.height = 1
        pc_msg.width = len(xyzrgb)
        pc_msg.fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
            PointField('rgb', 12, PointField.FLOAT32, 1)
        ]
        pc_msg.is_bigendian = False
        pc_msg.point_step = 16
        pc_msg.row_step = pc_msg.point_step * len(xyzrgb)
        pc_msg.is_dense = True
        pc_msg.data = xyzrgb.tobytes()

        return pc_msg

    def create_pointcloud(self, depth_mm, color_img, header):
        """Create PointCloud2 from depth image with RGB color."""
        if self.use_cupy:
            return self.create_pointcloud_cupy(depth_mm, color_img, header)

        h, w = depth_mm.shape

        # Cache intrinsics and meshgrid on first call / shape change
        if not hasattr(self, '_pc_cached_shape') or self._pc_cached_shape != (h, w):
            K = np.array(self.camera_info.K).reshape(3, 3)
            self._pc_fx = K[0, 0] * VGA_SIZE[0] / self.camera_info.width
            self._pc_fy = K[1, 1] * VGA_SIZE[1] / self.camera_info.height
            self._pc_cx = K[0, 2] * VGA_SIZE[0] / self.camera_info.width
            self._pc_cy = K[1, 2] * VGA_SIZE[1] / self.camera_info.height
            self._pc_xx, self._pc_yy = np.meshgrid(
                np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._pc_cached_shape = (h, w)

        # Subsample every 2nd pixel to reduce point count by 4x
        depth_sub = depth_mm[::2, ::2]
        color_sub = color_img[::2, ::2]
        h_sub, w_sub = depth_sub.shape

        if not hasattr(self, '_pc_sub_cached_shape') or self._pc_sub_cached_shape != (h_sub, w_sub):
            self._pc_sub_xx, self._pc_sub_yy = np.meshgrid(
                np.arange(w_sub, dtype=np.float32) * 2, np.arange(h_sub, dtype=np.float32) * 2)
            self._pc_sub_cached_shape = (h_sub, w_sub)

        depth_m = depth_sub.astype(np.float32) * 0.001

        valid_mask = (depth_m >= self.min_depth) & (depth_m <= 5.0)
        if not np.any(valid_mask):
            return None

        z = depth_m[valid_mask]
        x = (self._pc_sub_xx[valid_mask] - self._pc_cx) * z / self._pc_fx
        y = (self._pc_sub_yy[valid_mask] - self._pc_cy) * z / self._pc_fy

        points = np.stack((x, y, z), axis=1)
        colors = color_sub[valid_mask]

        if self.enable_voxel_filter and self.voxel_size > 0:
            voxel_indices = np.floor(points / self.voxel_size).astype(np.int32)
            voxel_ids = voxel_indices[:, 0] * 1000000 + voxel_indices[:, 1] * 1000 + voxel_indices[:, 2]
            _, unique_indices = np.unique(voxel_ids, return_index=True)
            points = points[unique_indices]
            colors = colors[unique_indices]

        if self.enable_outlier_removal and len(points) > 10:
            dist_sq = np.einsum('ij,ij->i', points, points)
            valid_mask_dist = dist_sq < 25.0  # 5.0^2
            points = points[valid_mask_dist]
            colors = colors[valid_mask_dist]

            if len(points) > 10:
                points, colors = self.remove_outliers_fast(points, colors,
                                                           radius=self.voxel_size * 3,
                                                           min_neighbors=6)

        if len(points) == 0:
            return None

        # Pack XYZRGB into contiguous float32 array
        rgb_packed = (colors[:, 2].astype(np.uint32) << 16) | \
                     (colors[:, 1].astype(np.uint32) << 8) | \
                     colors[:, 0].astype(np.uint32)
        rgb_float = rgb_packed.view(np.float32)

        xyzrgb = np.empty((len(points), 4), dtype=np.float32)
        xyzrgb[:, :3] = points
        xyzrgb[:, 3] = rgb_float

        pc_msg = PointCloud2()
        pc_msg.header = header
        if self.frame_id:
            pc_msg.header.frame_id = self.frame_id
        elif not pc_msg.header.frame_id and self.camera_info:
            pc_msg.header.frame_id = self.camera_info.header.frame_id
        pc_msg.height = 1
        pc_msg.width = len(xyzrgb)
        pc_msg.fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1),
            PointField('rgb', 12, PointField.FLOAT32, 1)
        ]
        pc_msg.is_bigendian = False
        pc_msg.point_step = 16
        pc_msg.row_step = pc_msg.point_step * len(xyzrgb)
        pc_msg.is_dense = True
        pc_msg.data = xyzrgb.tobytes()

        return pc_msg


if __name__ == '__main__':
    try:
        node = FastFStereoTRTNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
