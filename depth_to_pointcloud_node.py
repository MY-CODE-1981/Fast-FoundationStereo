#!/usr/bin/env python
"""
Local pointcloud generation node.
Subscribes to depth_raw (16UC1) + color/compressed (JPEG) + camera_info
and publishes PointCloud2 (XYZRGB).

Runs locally to avoid transferring heavy pointcloud data over the network.
"""
import rospy
import numpy as np
import cv2

from sensor_msgs.msg import Image, CompressedImage, CameraInfo, PointCloud2, PointField
from cv_bridge import CvBridge
from message_filters import Subscriber, ApproximateTimeSynchronizer

VGA_SIZE = (640, 510)


class DepthToPointcloudNode:
    def __init__(self):
        rospy.init_node('depth_to_pointcloud')

        self.bridge = CvBridge()
        self.frame_id = rospy.get_param('~frame_id', 'camera_optical')
        self.min_depth = rospy.get_param('~min_depth', 0.001)
        self.max_depth = rospy.get_param('~max_depth', 5.0)
        self.subsample = rospy.get_param('~subsample', 2)  # pixel skip factor
        self.enable_outlier_removal = rospy.get_param('~enable_outlier_removal', False)
        self.voxel_size = rospy.get_param('~voxel_size', 0.002)

        # Cached intrinsics / meshgrid
        self._cached_shape = None
        self._xx = None
        self._yy = None
        self._fx = None
        self._fy = None
        self._cx = None
        self._cy = None
        self.camera_info = None
        self.frame_count = 0

        # Publishers
        self.pc_pub = rospy.Publisher('stereo/depth_estimation/pointcloud',
                                     PointCloud2, queue_size=1)
        # Decompressed color (raw Image, VGA size, synced with depth_raw)
        self.color_pub = rospy.Publisher('stereo/depth_estimation/color_raw',
                                        Image, queue_size=1)

        # Subscribers (sync depth + color + camera_info)
        depth_sub = Subscriber('stereo/depth_estimation/depth_raw', Image)
        color_sub = Subscriber('stereo/depth_estimation/color/compressed', CompressedImage)
        info_sub = Subscriber('stereo/left/camera_info_rectified', CameraInfo)

        self.sync = ApproximateTimeSynchronizer(
            [depth_sub, color_sub, info_sub],
            queue_size=10,
            slop=0.15
        )
        self.sync.registerCallback(self.callback)

        rospy.loginfo(f"DepthToPointcloud node initialized (frame_id={self.frame_id}, subsample={self.subsample})")

    def callback(self, depth_msg, color_msg, info_msg):
        try:
            # Store camera info
            if self.camera_info is None:
                self.camera_info = info_msg
                K = np.array(info_msg.K).reshape(3, 3)
                self._fx = K[0, 0] * VGA_SIZE[0] / info_msg.width
                self._fy = K[1, 1] * VGA_SIZE[1] / info_msg.height
                self._cx = K[0, 2] * VGA_SIZE[0] / info_msg.width
                self._cy = K[1, 2] * VGA_SIZE[1] / info_msg.height
                rospy.loginfo(f"Camera intrinsics: fx={self._fx:.1f} fy={self._fy:.1f} cx={self._cx:.1f} cy={self._cy:.1f}")

            # Decode depth
            depth_mm = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="16UC1")

            # Decode color JPEG
            color_np = np.frombuffer(color_msg.data, np.uint8)
            color_img = cv2.imdecode(color_np, cv2.IMREAD_COLOR)
            if color_img is None:
                return

            # Publish decompressed color as raw Image (VGA, synced with depth)
            if color_img.shape[:2] != (VGA_SIZE[1], VGA_SIZE[0]):
                color_vga = cv2.resize(color_img, VGA_SIZE)
            else:
                color_vga = color_img
            color_raw_msg = self.bridge.cv2_to_imgmsg(color_vga, encoding='bgr8')
            color_raw_msg.header.stamp = depth_msg.header.stamp
            color_raw_msg.header.frame_id = self.frame_id
            self.color_pub.publish(color_raw_msg)

            # Subsample
            s = self.subsample
            depth_sub = depth_mm[::s, ::s]
            color_sub = color_img[::s, ::s]
            h_sub, w_sub = depth_sub.shape

            # Cache meshgrid
            if self._cached_shape != (h_sub, w_sub):
                self._xx, self._yy = np.meshgrid(
                    np.arange(w_sub, dtype=np.float32) * s,
                    np.arange(h_sub, dtype=np.float32) * s)
                self._cached_shape = (h_sub, w_sub)

            depth_m = depth_sub.astype(np.float32) * 0.001

            valid = (depth_m >= self.min_depth) & (depth_m <= self.max_depth)
            if not np.any(valid):
                return

            z = depth_m[valid]
            x = (self._xx[valid] - self._cx) * z / self._fx
            y = (self._yy[valid] - self._cy) * z / self._fy

            points = np.stack((x, y, z), axis=1)
            colors = color_sub[valid]

            # Outlier removal
            if self.enable_outlier_removal and len(points) > 10:
                dist_sq = np.einsum('ij,ij->i', points, points)
                mask = dist_sq < (self.max_depth ** 2)
                points = points[mask]
                colors = colors[mask]

                if len(points) > 10:
                    grid_size = self.voxel_size * 3
                    gc = np.floor(points / grid_size).astype(np.int32)
                    gids = gc[:, 0] * 1000000 + gc[:, 1] * 1000 + gc[:, 2]
                    _, inv, cnts = np.unique(gids, return_inverse=True, return_counts=True)
                    points = points[cnts[inv] >= 6]
                    colors = colors[cnts[inv] >= 6]

            if len(points) == 0:
                return

            # Pack XYZRGB
            rgb_packed = (colors[:, 2].astype(np.uint32) << 16) | \
                         (colors[:, 1].astype(np.uint32) << 8) | \
                         colors[:, 0].astype(np.uint32)
            rgb_float = rgb_packed.view(np.float32)

            xyzrgb = np.empty((len(points), 4), dtype=np.float32)
            xyzrgb[:, :3] = points
            xyzrgb[:, 3] = rgb_float

            pc_msg = PointCloud2()
            pc_msg.header = depth_msg.header
            pc_msg.header.frame_id = self.frame_id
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
            pc_msg.row_step = 16 * len(xyzrgb)
            pc_msg.is_dense = True
            pc_msg.data = xyzrgb.tobytes()

            self.pc_pub.publish(pc_msg)

            self.frame_count += 1
            if self.frame_count <= 2 or self.frame_count % 60 == 0:
                rospy.loginfo(f"Pointcloud: {len(xyzrgb)} points")

        except Exception as e:
            rospy.logerr(f"DepthToPointcloud error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    try:
        node = DepthToPointcloudNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
