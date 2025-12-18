# Copyright (c) Meta Platforms, Inc. and affiliates.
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

from collections import deque
from typing import Sequence

import aria.sdk as aria
import fastplotlib as fpl
import numpy as np
from common import ctrl_c_handler

from projectaria_tools.core.sensor_data import (
    BarometerData,
    ImageDataRecord,
    MotionData,
)

# Enable debug printing for gaze projection
ENABLE_GAZE_DEBUG = True
_PRINTED_RECORD_ATTRS = set()
NANOSECOND = 1e-9


class TemporalWindowPlot:
    """
    Manage an fastplotlib plot with streaming data, showing the most recent values.
    """

    def __init__(
        self,
        axes,
        title: str,
        dim: int,
        window_duration_sec: float = 4,
    ):
        self.axes = axes
        self.title = title
        self.window_duration = window_duration_sec
        self.timestamps = deque()
        self.samples = [deque() for _ in range(dim)]
        self.axes.add_animations(self.update)
        self.count = 0

    def add_samples(self, timestamp_ns: float, samples: Sequence[float]):
        # Convert timestamp to seconds
        timestamp = timestamp_ns * NANOSECOND

        # Remove old data outside of the window
        while (
            self.timestamps and (timestamp - self.timestamps[0]) > self.window_duration
        ):
            self.timestamps.popleft()
            for sample in self.samples:
                sample.popleft()

        # Add new data
        self.timestamps.append(timestamp)
        for i, sample in enumerate(samples):
            self.samples[i].append(sample)

    def update(self):
        if not self.timestamps:
            return
        self.axes.clear()
        self.line_collection = self.axes.add_line_collection(
            [np.asarray(s, dtype="float32") for s in self.samples],
            cmap="tab10",
        )
        self.axes.auto_scale()
        self.axes.set_title(self.title)
        self.axes.center_title()


class AriaVisualizer:
    """
    Example Aria visualiser class
    """

    def __init__(self):
        # Create a fastplotlib grid layout
        self.plots = fpl.GridPlot(shape=(3, 4), size=(1600, 1000))

        # Create the image axes
        image_axes = self.plots[0, :]
        (rgb_axes, slam1_axes, slam2_axes, et_axes) = image_axes

        self.image_plot = {
            aria.CameraId.Rgb: rgb_axes.add_image(
                np.zeros((1408, 1408, 3), dtype="uint8"),
                vmin=0,
                vmax=255,
            ),
            aria.CameraId.Slam1: slam1_axes.add_image(
                np.zeros((640, 480), dtype="uint8"),
                vmin=0,
                vmax=255,
                cmap="gray",
            ),
            aria.CameraId.Slam2: slam2_axes.add_image(
                np.zeros((640, 480), dtype="uint8"),
                vmin=0,
                vmax=255,
                cmap="gray",
            ),
            aria.CameraId.EyeTrack: et_axes.add_image(
                np.zeros((240, 640), dtype="uint8"),
                vmin=0,
                vmax=255,
                cmap="gray",
            ),
        }

        titles = ["Front RGB", "Left SLAM", "Right SLAM", "Eye Track"]
        for axes, title in zip(image_axes, titles):
            axes.set_title(title)

        # Create the sensor plots
        self.sensor_plot = {
            "accel": [
                TemporalWindowPlot(axes, f"IMU{idx} accel", 3)
                for idx, axes in enumerate(self.plots[1, 0:2])
            ],
            "gyro": [
                TemporalWindowPlot(axes, f"IMU{idx} gyro", 3)
                for idx, axes in enumerate(self.plots[1, 2:4])
            ],
            "magneto": TemporalWindowPlot(self.plots[2, 0], "Magnetometer", 3),
            "baro": TemporalWindowPlot(self.plots[2, 1], "Barometer", 1),
        }

    def render_loop(self):

        # Show the plots
        self.plots.show()

        with ctrl_c_handler(self.stop):
            # Run event loop until stopped
            fpl.run()

    def stop(self):
        self.plots.close()


class BaseStreamingClientObserver:
    """
    Streaming client observer class. Describes all available callbacks that are invoked by the
    streaming client.
    """

    def on_image_received(self, image: np.array, record: ImageDataRecord) -> None:
        pass

    def on_imu_received(self, samples: Sequence[MotionData], imu_idx: int) -> None:
        pass

    def on_magneto_received(self, sample: MotionData) -> None:
        pass

    def on_baro_received(self, sample: BarometerData) -> None:
        pass

    def on_streaming_client_failure(self, reason: aria.ErrorCode, message: str) -> None:
        pass


class AriaVisualizerStreamingClientObserver(BaseStreamingClientObserver):
    """
    Example implementation of the streaming client observer class.
    Set an instance of this class as the observer of the streaming client using
    set_streaming_client_observer().
    """

    def __init__(self, visualizer: AriaVisualizer):
        self.visualizer = visualizer

    def on_image_received(self, image: np.array, record: ImageDataRecord) -> None:
        # Rotate images to match the orientation of the camera
        if record.camera_id != aria.CameraId.EyeTrack:
            image = np.rot90(image)
        else:
            image = np.rot90(image, 2)

        # Debug: print record attribute names once per camera to discover gaze fields
        try:
            cid = int(record.camera_id)
        except Exception:
            cid = record.camera_id
        if ENABLE_GAZE_DEBUG and cid not in _PRINTED_RECORD_ATTRS:
            try:
                attrs = [a for a in dir(record) if not a.startswith('_')]
                print(f"[gaze-debug] record attrs for camera {cid}:", attrs)
            except Exception as e:
                print(f"[gaze-debug] failed to list record attrs: {e}")
            _PRINTED_RECORD_ATTRS.add(cid)

        # Update the image
        # Draw gaze overlay if available and applicable
        try:
            img_with_overlay = self._overlay_gaze_if_available(image, record)
        except Exception:
            img_with_overlay = image

        self.visualizer.image_plot[record.camera_id].data = img_with_overlay

    def _overlay_gaze_if_available(self, image: np.array, record: ImageDataRecord) -> np.array:
        # Attempt to find a 3D gaze point or gaze ray in the record and project it
        # to the provided image using available intrinsics/extrinsics. This uses
        # a set of heuristics to remain robust across SDK versions.

        # Work on a copy to avoid mutating original
        img = image.copy()

        # Try to find a 3D gaze point first
        gaze_point = None

        # Common attribute names to check
        candidates = [
            "gaze_point_m",
            "gaze_point",
            "gaze_point_in_world_m",
            "gaze_point_in_world",
        ]
        for name in candidates:
            if hasattr(record, name):
                gaze_point = np.asarray(getattr(record, name)).reshape(3)
                break

        # If not available, try origin+direction
        if gaze_point is None:
            if ENABLE_GAZE_DEBUG:
                print(f"[gaze-debug] no direct gaze_point attribute on record for camera {record.camera_id}")
            # Try to use projectaria_tools MPS helpers if available: prefer yaw/pitch inputs
            try:
                from projectaria_tools.core import mps
                from projectaria_tools.core import calibration as parc
            except Exception:
                mps = None
                parc = None

            if mps is not None:
                if ENABLE_GAZE_DEBUG:
                    print("[gaze-debug] projectaria_tools.mps available")
                # Look for yaw/pitch attributes in several possible names
                yaw = None
                pitch = None
                left_yaw = None
                right_yaw = None
                for n in ("left_yaw_rads", "left_yaw", "left_gaze_yaw_rads", "left_gaze_yaw"):
                    if hasattr(record, n):
                        left_yaw = float(getattr(record, n))
                        break
                for n in ("right_yaw_rads", "right_yaw", "right_gaze_yaw_rads", "right_gaze_yaw"):
                    if hasattr(record, n):
                        right_yaw = float(getattr(record, n))
                        break
                for n in ("pitch_rads", "pitch", "gaze_pitch_rads", "gaze_pitch"):
                    if hasattr(record, n):
                        pitch = float(getattr(record, n))
                        break

                # Also allow an EyeGaze object on the record
                eyegaze_obj = None
                for n in ("eye_gaze", "eyegaze", "mps_eyegaze"):
                    if hasattr(record, n):
                        eyegaze_obj = getattr(record, n)
                        break

                if eyegaze_obj is not None:
                    # try to extract left/right yaw and pitch from object
                    for attr in ("left_yaw_rads", "left_yaw", "left_yaw_rad"):
                        if hasattr(eyegaze_obj, attr):
                            left_yaw = float(getattr(eyegaze_obj, attr))
                            break
                    for attr in ("right_yaw_rads", "right_yaw", "right_yaw_rad"):
                        if hasattr(eyegaze_obj, attr):
                            right_yaw = float(getattr(eyegaze_obj, attr))
                            break
                    for attr in ("pitch_rads", "pitch", "pitch_rad"):
                        if hasattr(eyegaze_obj, attr):
                            pitch = float(getattr(eyegaze_obj, attr))
                            break

                try:
                    if left_yaw is not None and right_yaw is not None and pitch is not None:
                        # compute depth and combined gaze (best effort)
                        try:
                            depth_m, comb_yaw, comb_pitch = mps.compute_depth_and_combined_gaze_direction(
                                left_yaw, right_yaw, pitch
                            )
                            # get point in CPF
                            gaze_pt = mps.get_eyegaze_point_at_depth(comb_yaw, comb_pitch, depth_m)
                            gaze_point = np.asarray(gaze_pt).reshape(3)
                            if ENABLE_GAZE_DEBUG:
                                print(f"[gaze-debug] mps produced gaze_point (CPF): {gaze_point}, depth={depth_m}")
                        except Exception:
                            # fallback to computing a point at fixed depth 1m
                            try:
                                comb_yaw = (left_yaw + right_yaw) / 2.0
                                gaze_pt = mps.get_eyegaze_point_at_depth(comb_yaw, pitch, 1.0)
                                gaze_point = np.asarray(gaze_pt).reshape(3)
                                if ENABLE_GAZE_DEBUG:
                                    print(f"[gaze-debug] mps fallback gaze_point (CPF) at 1m: {gaze_point}")
                            except Exception:
                                gaze_point = None
                except Exception:
                    gaze_point = None

            # end mps attempt
            origin = None
            direction = None
            if hasattr(record, "gaze_origin_m") and hasattr(record, "gaze_direction"):
                origin = np.asarray(getattr(record, "gaze_origin_m")).reshape(3)
                direction = np.asarray(getattr(record, "gaze_direction")).reshape(3)
            else:
                # try other naming variants
                if hasattr(record, "eye_gaze_origin") and hasattr(record, "eye_gaze_direction"):
                    origin = np.asarray(getattr(record, "eye_gaze_origin")).reshape(3)
                    direction = np.asarray(getattr(record, "eye_gaze_direction")).reshape(3)

            if origin is not None and direction is not None:
                # pick a point along the ray 10 meters ahead
                gaze_point = origin + direction / (np.linalg.norm(direction) + 1e-12) * 10.0

        if gaze_point is None:
            if ENABLE_GAZE_DEBUG:
                print(f"[gaze-debug] no gaze_point could be determined for camera {record.camera_id}")
            return img

        # Now find camera intrinsics and extrinsics to project the 3D point
        intr = None
        fx = fy = cx = cy = None
        # heuristics for intrinsics
        if hasattr(record, "intrinsics"):
            intr = getattr(record, "intrinsics")
        else:
            for attr in ("camera_intrinsics", "intrinsic", "camera_matrix"):
                if hasattr(record, attr):
                    intr = getattr(record, attr)
                    break

        # intr may be a dict-like or object with fx, fy, cx, cy or focal/pp
        if intr is not None:
            try:
                # common fields
                fx = getattr(intr, "fx", None) or (intr.get("fx") if hasattr(intr, "get") else None)
                fy = getattr(intr, "fy", None) or (intr.get("fy") if hasattr(intr, "get") else None)
                cx = getattr(intr, "cx", None) or (intr.get("cx") if hasattr(intr, "get") else None)
                cy = getattr(intr, "cy", None) or (intr.get("cy") if hasattr(intr, "get") else None)
            except Exception:
                fx = fy = cx = cy = None

        # Fallback: try camera_model with focal_length and principal_point
        if fx is None and hasattr(record, "camera_model"):
            cm = getattr(record, "camera_model")
            fx = getattr(cm, "focal_length_px", None) or getattr(cm, "fx", None)
            fy = getattr(cm, "focal_length_px", None) or getattr(cm, "fy", None)
            pp = getattr(cm, "principal_point_px", None) or getattr(cm, "principal_point", None)
            if pp is not None:
                try:
                    cx, cy = pp
                except Exception:
                    pass

        # If any missing, try to infer from image shape (assume square-ish focal)
        h, w = img.shape[:2]
        if fx is None or fy is None:
            fx = fy = max(w, h) * 0.8
        if cx is None or cy is None:
            cx = w / 2.0
            cy = h / 2.0
        if ENABLE_GAZE_DEBUG:
            print(f"[gaze-debug] using intrinsics fx={fx},fy={fy},cx={cx},cy={cy} for image {w}x{h}")

        # Transform gaze_point into camera coordinates
        # Try to find a transform from world to this camera
        point_cam = None

        # If record has a camera_to_world (4x4) matrix, invert it
        if hasattr(record, "camera_to_world"):
            cam2world = np.asarray(getattr(record, "camera_to_world"))
            if cam2world.shape == (4, 4):
                world2cam = np.linalg.inv(cam2world)
                p_h = np.hstack([gaze_point, 1.0])
                p_cam_h = world2cam @ p_h
                point_cam = p_cam_h[:3]

        # other common names
        if point_cam is None:
            for name in ("pose", "camera_pose", "camera_in_world", "camera_to_head_transform"):
                if hasattr(record, name):
                    val = getattr(record, name)
                    try:
                        mat = np.asarray(val)
                        if mat.shape == (4, 4):
                            world2cam = np.linalg.inv(mat)
                            p_h = np.hstack([gaze_point, 1.0])
                            p_cam_h = world2cam @ p_h
                            point_cam = p_cam_h[:3]
                            break
                    except Exception:
                        continue

        # If still None, assume gaze_point is in camera coordinates already
        if point_cam is None:
            point_cam = gaze_point
        if ENABLE_GAZE_DEBUG:
            print(f"[gaze-debug] point_cam (pre-projection) = {point_cam}")

        X, Y, Z = point_cam
        if Z <= 1e-6:
            if ENABLE_GAZE_DEBUG:
                print(f"[gaze-debug] point behind camera or Z too small: Z={Z}")
            return img

        u = fx * (X / Z) + cx
        v = fy * (Y / Z) + cy

        iu = int(round(u))
        iv = int(round(v))
        if ENABLE_GAZE_DEBUG:
            print(f"[gaze-debug] projected (u,v)=({u:.2f},{v:.2f}) -> (iu,iv)=({iu},{iv}), image size=({w},{h})")

        # Draw a small filled circle (radius 6 px)
        r = 6
        color = (255, 0, 0) if img.ndim == 3 else 255
        for dy in range(-r, r + 1):
            y = iv + dy
            if y < 0 or y >= h:
                continue
            for dx in range(-r, r + 1):
                x = iu + dx
                if x < 0 or x >= w:
                    continue
                if dx * dx + dy * dy <= r * r:
                    if img.ndim == 3:
                        img[y, x] = color
                    else:
                        img[y, x] = color

        return img

    def on_imu_received(self, samples: Sequence[MotionData], imu_idx: int) -> None:
        # Only plot the first IMU sample per batch
        sample = samples[0]
        self.visualizer.sensor_plot["accel"][imu_idx].add_samples(
            sample.capture_timestamp_ns, sample.accel_msec2
        )
        self.visualizer.sensor_plot["gyro"][imu_idx].add_samples(
            sample.capture_timestamp_ns, sample.gyro_radsec
        )

    def on_magneto_received(self, sample: MotionData) -> None:
        self.visualizer.sensor_plot["magneto"].add_samples(
            sample.capture_timestamp_ns, sample.mag_tesla
        )

    def on_baro_received(self, sample: BarometerData) -> None:
        self.visualizer.sensor_plot["baro"].add_samples(
            sample.capture_timestamp_ns, [sample.pressure]
        )

    def on_streaming_client_failure(self, reason: aria.ErrorCode, message: str) -> None:
        print(f"Streaming Client Failure: {reason}: {message}")
