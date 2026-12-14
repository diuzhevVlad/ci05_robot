"""Publish live calibrated stereo depth from the lab's ZED 2i (SN 33890767)."""
import configparser
from array import array
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField

DEVICE = '/dev/v4l/by-id/usb-Technologies__Inc._ZED_2i_OV0001-video-index0'
SIZE = (640, 360)
FRAME = 'zed_left_rectified_optical_frame'


def stereo_geometry():
    cfg = configparser.ConfigParser()
    with (Path(get_package_share_directory('ci05_manipulator'))/'config/SN33890767.conf').open() as calibration:
        cfg.read_file(calibration)
    cameras = []
    for side in ('LEFT', 'RIGHT'):
        c = cfg[f'{side}_CAM_HD']
        fx, fy, cx, cy = (c.getfloat(k) for k in ('fx','fy','cx','cy'))
        # Resize HD 1280x720 to 640x360, preserving OpenCV pixel centers.
        K = np.array([[fx/2, 0, (cx+.5)/2-.5], [0, fy/2, (cy+.5)/2-.5], [0,0,1]])
        distortion = np.array([c.getfloat(k) for k in ('k1','k2','p1','p2','k3')])
        cameras.append((K, distortion))
    stereo = cfg['STEREO']
    R = cv2.Rodrigues(np.array([stereo.getfloat(k) for k in ('RX_HD','CV_HD','RZ_HD')]))[0]
    T = np.array([-stereo.getfloat('Baseline'),stereo.getfloat('TY'),stereo.getfloat('TZ')])/1000.
    r1,r2,p1,p2,*_ = cv2.stereoRectify(*cameras[0],*cameras[1],SIZE,R,T.reshape(3,1),
                                         flags=cv2.CALIB_ZERO_DISPARITY,alpha=0)
    return cameras,r1,r2,p1,p2


def rectification():
    cameras,r1,r2,p1,p2 = stereo_geometry()
    maps = [cv2.initUndistortRectifyMap(k,d,r,p,SIZE,cv2.CV_16SC2)
            for (k,d),r,p in zip(cameras,(r1,r2),(p1,p2))]
    return maps, p1, abs(p2[0,3])


class ImageTopics:
    """Publish matching left color, optical Z in meters and camera intrinsics."""
    def __init__(self, node, projection):
        self.bridge = CvBridge()
        self.left = node.create_publisher(Image, '/zed/left/image_rect_color', 1)
        self.depth = node.create_publisher(Image, '/zed/depth/image', 1)
        self.color = node.create_publisher(Image, '/zed/depth/color', 1)
        self.camera_info = node.create_publisher(CameraInfo, '/zed/left/camera_info', 1)
        self.points = node.create_publisher(PointCloud2, '/zed/points', 1)
        self.ray_x = (np.arange(SIZE[0], dtype=np.float32) - projection[0, 2]) / projection[0, 0]
        self.ray_y = (np.arange(SIZE[1], dtype=np.float32) - projection[1, 2]) / projection[1, 1]
        self.info = CameraInfo(width=SIZE[0], height=SIZE[1], distortion_model='plumb_bob')
        self.info.header.frame_id = FRAME
        self.info.k = projection[:, :3].ravel().tolist()
        self.info.p = projection.ravel().tolist()
        self.info.r = np.eye(3).ravel().tolist()
        self.info.d = [0.] * 5

    def publish(self, stamp, left, meters):
        self.info.header.stamp = stamp
        image = self.bridge.cv2_to_imgmsg(left, encoding='bgr8')
        image.header = self.info.header
        self.left.publish(image)
        self.camera_info.publish(self.info)
        if meters is None:
            return
        valid = np.isfinite(meters) & (meters > 0)
        meters[~valid] = np.nan
        intensity = np.zeros(meters.shape, np.uint8)
        intensity[valid] = np.uint8(np.clip((5. - meters[valid]) / (5. - .45), 0, 1) * 255)
        heat = cv2.applyColorMap(intensity, cv2.COLORMAP_TURBO)
        heat[~valid] = 0
        for pub, data, encoding in [(self.depth, meters, '32FC1'), (self.color, heat, 'bgr8')]:
            msg = self.bridge.cv2_to_imgmsg(data, encoding=encoding)
            msg.header = self.info.header
            pub.publish(msg)
        if self.points.get_subscription_count():
            self.publish_points(left, meters)

    def publish_points(self, bgr, meters):
        height, width = meters.shape
        layout = [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('rgb', '<u4')]
        samples = np.empty((height, width), dtype=layout)
        samples['x'] = meters * self.ray_x
        samples['y'] = meters * self.ray_y[:, None]
        samples['z'] = meters
        samples['rgb'] = (bgr[:, :, 2].astype(np.uint32) << 16
                          | bgr[:, :, 1].astype(np.uint32) << 8 | bgr[:, :, 0])
        fields = [PointField(name=name, offset=samples.dtype.fields[name][1], count=1,
                             datatype=PointField.UINT32 if name == 'rgb' else PointField.FLOAT32)
                  for name, _ in layout]
        data = array('B')
        data.frombytes(memoryview(samples).cast('B'))
        self.points.publish(PointCloud2(header=self.info.header, height=height, width=width,
                                        fields=fields, is_bigendian=False, is_dense=False,
                                        point_step=samples.itemsize, row_step=samples.strides[0], data=data))


# SDK units for this ZED 2i under the lab lights (HD720, 15 Hz).
SDK_IMAGE_SETTINGS = {
    'AEC_AGC': 0, 'WHITEBALANCE_AUTO': 0,
    'EXPOSURE': 48, 'GAIN': 27, 'WHITEBALANCE_TEMPERATURE': 4700,
    'BRIGHTNESS': 4, 'CONTRAST': 4, 'SATURATION': 4, 'HUE': 0,
    'GAMMA': 1, 'SHARPNESS': 0,
}


def reduce_magenta(bgr):
    """Neutralize the lab ZED profile's magenta cast in muted colors."""
    blue, green, red = cv2.split(bgr.astype(np.float32))
    peak = np.maximum(np.maximum(blue, green), red)
    low = np.minimum(np.minimum(blue, green), red)
    saturation = (peak - low) / np.maximum(peak, 1.)
    magenta = np.clip((np.minimum(blue, red) - green) / 8., 0., 1.)
    # Keep corrections out of saturated colors and feather the transition.
    strength = .9 * magenta * np.clip((.55 - saturation) / .25, 0., 1.)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    result = bgr + strength[:, :, None] * (gray[:, :, None].astype(np.float32) - bgr)
    return np.rint(result).astype(np.uint8)


def apply_sdk_image_settings(camera, sl, settings):
    for name, value in settings.items():
        status = camera.set_camera_settings(sl.VIDEO_SETTINGS[name], value)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'Could not set ZED {name}={value}: {status}')
    for name, expected in settings.items():
        status, actual = camera.get_camera_settings(sl.VIDEO_SETTINGS[name])
        if status != sl.ERROR_CODE.SUCCESS or actual != expected:
            raise RuntimeError(f'ZED {name} readback {actual}, expected {expected}: {status}')


def stream_sdk(node, enable_depth=True, camera_fps=15):
    import pyzed.sl as sl
    from rcl_interfaces.msg import IntegerRange, ParameterDescriptor
    from rclpy.time import Time

    manual = ParameterDescriptor(read_only=True, integer_range=[IntegerRange(from_value=0, to_value=100, step=1)])
    settings = dict(SDK_IMAGE_SETTINGS)
    for key in ('EXPOSURE', 'GAIN'):
        settings[key] = node.declare_parameter(key.lower(), settings[key], descriptor=manual).value

    depth_mode = sl.DEPTH_MODE.NEURAL if enable_depth else sl.DEPTH_MODE.NONE
    params = sl.InitParameters(camera_resolution=sl.RESOLUTION.HD720, camera_fps=camera_fps,
                               depth_mode=depth_mode, coordinate_units=sl.UNIT.METER,
                               depth_stabilization=0, camera_disable_self_calib=True, enable_image_enhancement=False,
                               depth_precision=sl.DEPTH_PRECISION.FP16, depth_compute_device=sl.DEPTH_COMPUTE_DEVICE.GPU,
                               optional_settings_path=get_package_share_directory('ci05_manipulator') + '/config')
    params.set_from_serial_number(33890767)
    camera = sl.Camera()
    try:
        status = camera.open(params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'Could not open ZED 2i at {camera_fps} fps with {depth_mode.name} depth: {status}')
        apply_sdk_image_settings(camera, sl, settings)
        actual = camera.get_init_parameters()
        size = sl.Resolution(*SIZE)
        info = camera.get_camera_information(size)
        if info.serial_number != 33890767 or actual.depth_mode != depth_mode:
            raise RuntimeError(f'Unexpected ZED camera or depth mode: {info.serial_number}, {actual.depth_mode}')
        if actual.camera_fps != camera_fps:
            raise RuntimeError(f'ZED negotiated {actual.camera_fps} fps, expected {camera_fps}')
        intr = info.camera_configuration.calibration_parameters.left_cam
        projection = np.array([[intr.fx, 0., intr.cx, 0.], [0., intr.fy, intr.cy, 0.], [0., 0., 1., 0.]])
        topics = ImageTopics(node, projection)
        image, depth = sl.Mat(), sl.Mat()
        runtime = sl.RuntimeParameters(enable_fill_mode=False, confidence_threshold=100,
                                       texture_confidence_threshold=100, remove_saturated_areas=False)
        node.get_logger().info(f'ZED SDK {sl.Camera.get_sdk_version()}, serial {info.serial_number}, '
                               f'{actual.depth_mode.name} {actual.depth_precision.name} depth at {size.width}x{size.height}; '
                               f'fixed settings {settings}')
        restore_settings = False
        while rclpy.ok():
            runtime.enable_depth = enable_depth and node.get_parameter('depth_active').value
            status = camera.grab(runtime)
            if status.value > sl.ERROR_CODE.SUCCESS.value:
                raise RuntimeError(f'ZED grab failed: {status}')
            if status in (sl.ERROR_CODE.CAMERA_REBOOTING, sl.ERROR_CODE.CORRUPTED_FRAME):
                restore_settings |= status == sl.ERROR_CODE.CAMERA_REBOOTING
                node.get_logger().warning(f'Skipping ZED frame: {status}', throttle_duration_sec=2.)
                continue
            if restore_settings:
                apply_sdk_image_settings(camera, sl, settings)
                restore_settings = False
                continue
            image_status = camera.retrieve_image(image, sl.VIEW.LEFT_BGRA, sl.MEM.CPU, size)
            if image_status != sl.ERROR_CODE.SUCCESS:
                raise RuntimeError(f'ZED image retrieval failed: {image_status}')
            meters = None
            if runtime.enable_depth:
                depth_status = camera.retrieve_measure(depth, sl.MEASURE.DEPTH, sl.MEM.CPU, size)
                if depth_status != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f'ZED depth retrieval failed: {depth_status}')
                meters = depth.get_data().copy()
            stamp = Time(nanoseconds=camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()).to_msg()
            left = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
            topics.publish(stamp, reduce_magenta(left), meters)
            rclpy.spin_once(node, timeout_sec=0.)
    finally:
        camera.close()


def stream_sgbm(node):
    maps, projection, fb = rectification()
    topics = ImageTopics(node, projection)
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=128, blockSize=5,
                                    P1=8*25, P2=32*25, disp12MaxDiff=1, uniquenessRatio=10,
                                    speckleWindowSize=80, speckleRange=2, preFilterCap=31,
                                    mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    camera = cv2.VideoCapture(DEVICE, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError('ZED 2i unavailable; close other camera viewers')
        for prop, value in [(cv2.CAP_PROP_FRAME_WIDTH,2560), (cv2.CAP_PROP_FRAME_HEIGHT,720),
                            (cv2.CAP_PROP_FPS,15), (cv2.CAP_PROP_BUFFERSIZE,2)]:
            if not camera.set(prop, value):
                raise RuntimeError(f'Cannot set camera property {prop} to {value}')
        node.get_logger().info('ZED 2i OpenCV SGBM depth at 640x360')
        while rclpy.ok():
            ok, pair = camera.read()
            if not ok or pair.shape[:2] != (720,2560):
                raise RuntimeError('Missing HD stereo pair from ZED 2i')
            stamp = node.get_clock().now().to_msg()
            views = [cv2.remap(cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA), *remap, cv2.INTER_LINEAR)
                     for im, remap in zip(np.hsplit(pair,2), maps)]
            meters = None
            if node.get_parameter('depth_active').value:
                gray = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in views]
                disparity = matcher.compute(*gray).astype(np.float32)/16.
                meters = np.full(disparity.shape, np.nan, np.float32)
                np.divide(fb, disparity, out=meters, where=disparity>0)
            topics.publish(stamp, views[0], meters)
            rclpy.spin_once(node, timeout_sec=0.)
    finally:
        camera.release()


def main():
    cv2.setNumThreads(2)
    with rclpy.init():
        node = Node('zed_stereo_depth')
        try:
            backend = node.declare_parameter('depth_backend', 'sdk').value
            enable_depth = node.declare_parameter('enable_depth', True).value
            camera_fps = node.declare_parameter('camera_fps', 15).value
            if enable_depth:
                node.declare_parameter('depth_active', True)
            if backend == 'sdk':
                stream_sdk(node, enable_depth, camera_fps)
            elif backend == 'sgbm':
                if not enable_depth:
                    raise ValueError('RGB-only capture requires the ZED SDK backend')
                stream_sgbm(node)
            else:
                raise ValueError(f'Unknown depth_backend: {backend}')
        except (KeyboardInterrupt, ExternalShutdownException):
            pass
        except RuntimeError:
            if rclpy.ok():
                raise
        finally:
            node.destroy_node()


if __name__ == '__main__':
    main()
