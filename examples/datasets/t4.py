"""Parser and torch dataset for the TIER IV T4 dataset format.

Reads a local T4 dataset through `t4-devkit <https://github.com/tier4/t4-devkit>`_
and exposes it in the layout the gsplat/SplatAD rasterizers expect:

* camera poses as world-to-camera matrices in OpenCV convention (x right, y down,
  z forward), which is the convention T4/nuScenes already stores camera extrinsics in,
* pinhole intrinsics scaled to the loaded image resolution,
* a lidar point cloud accumulated in world coordinates, used to initialize Gaussians.

A T4 dataset directory looks like::

    <root>/
        annotation/*.json      # sensor, calibrated_sensor, ego_pose, sample, sample_data, ...
        data/CAM_FRONT/*.jpg
        data/LIDAR_CONCAT/*.pcd.bin

Some releases nest that layout one level deeper (``<root>/0/annotation``); both are
accepted by :func:`find_t4_scenes`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

DEFAULT_CAMERAS = (
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

# Categories whose annotated boxes are treated as potentially moving. Everything else
# (barriers, traffic cones, ...) is static and may safely be baked into the scene.
DYNAMIC_KEYWORDS = ("vehicle", "car", "truck", "bus", "trailer", "motorcycle",
                    "bicycle", "pedestrian", "human", "rider", "animal")


def find_t4_scenes(root: str) -> List[str]:
    """Return every T4 scene directory under ``root``.

    A scene directory is one that directly contains an ``annotation`` folder. ``root``
    itself is returned if it is already a scene.
    """
    root = os.path.abspath(os.path.expanduser(root))
    if os.path.isdir(os.path.join(root, "annotation")):
        return [root]

    scenes = []
    for dirpath, dirnames, _ in os.walk(root):
        if "annotation" in dirnames:
            scenes.append(dirpath)
            # Do not descend into a scene we already matched.
            dirnames[:] = []
    return sorted(scenes)


def _transform_matrix(translation: np.ndarray, rotation) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a T4 translation + quaternion."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rotation.rotation_matrix
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)
    return mat


@dataclass
class CameraFrame:
    """A single posed camera image."""

    image_path: str
    K: np.ndarray  # [3, 3] intrinsics at the *loaded* resolution
    camtoworld: np.ndarray  # [4, 4] camera-to-world, OpenCV convention
    width: int
    height: int
    channel: str
    timestamp: int
    sample_index: int


class T4Parser:
    """Parses a single T4 scene into posed camera frames and a lidar point cloud.

    Args:
        data_root: Path to the T4 scene directory (the one containing ``annotation``).
        cameras: Camera channels to load.
        downscale: Integer factor by which images are downscaled when loaded.
        frame_stride: Keep every ``frame_stride``-th sample (keyframe) of the scene.
        max_frames: Optional cap on the number of samples kept.
        lidar_channel: Lidar channel used for point cloud initialization.
        lidar_stride: Keep every ``lidar_stride``-th sample when accumulating lidar.
        max_init_points: Random subsample cap for the accumulated point cloud.
        exclude_dynamic_points: Drop accumulated lidar points that fall inside an
            annotated dynamic 3D box. Those points smear across the sequence because
            this parser models a static world.
    """

    def __init__(
        self,
        data_root: str,
        cameras: Optional[Sequence[str]] = None,
        downscale: int = 2,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        lidar_channel: str = "LIDAR_CONCAT",
        lidar_stride: int = 5,
        max_init_points: int = 1_000_000,
        exclude_dynamic_points: bool = True,
    ):
        from t4_devkit import T4Devkit

        self.data_root = os.path.abspath(os.path.expanduser(data_root))
        self.downscale = int(downscale)
        self.lidar_channel = lidar_channel

        self.t4 = T4Devkit(self.data_root, verbose=False)

        # Channel names vary between T4 releases (nuScenes-style rigs, TIER IV rigs
        # with *_WIDE variants, ...), so fall back to whatever the scene declares.
        if cameras is None:
            cameras = [
                s.channel
                for s in self.t4.sensor
                if str(getattr(s.modality, "value", s.modality)).lower() == "camera"
            ]
        self.cameras = list(cameras)

        samples = self._ordered_samples()
        samples = samples[::frame_stride]
        if max_frames is not None:
            samples = samples[:max_frames]
        self.samples = samples

        self.frames: List[CameraFrame] = []
        for sample_index, sample in enumerate(samples):
            for channel in self.cameras:
                frame = self._build_camera_frame(sample, channel, sample_index)
                if frame is not None:
                    self.frames.append(frame)

        if not self.frames:
            raise RuntimeError(
                f"No camera frames found in {self.data_root} for channels {self.cameras}"
            )

        # Center the world on the mean camera position. T4 poses live in a map frame
        # whose origin can be hundreds of metres away, which hurts float32 precision
        # in the rasterizer.
        cam_positions = np.stack([f.camtoworld[:3, 3] for f in self.frames])
        self.scene_center = cam_positions.mean(axis=0)
        for frame in self.frames:
            frame.camtoworld[:3, 3] -= self.scene_center
        cam_positions = cam_positions - self.scene_center

        # Radius of the camera trajectory; DefaultStrategy normalizes 3D scales by it.
        self.scene_scale = float(
            np.linalg.norm(cam_positions - cam_positions.mean(axis=0), axis=1).max()
        )

        self.points, self.points_rgb = self._accumulate_lidar(
            samples[::lidar_stride], max_init_points, exclude_dynamic_points
        )

    # -- scene traversal ---------------------------------------------------------

    def _ordered_samples(self) -> List:
        """Samples in temporal order, following the ``next`` chain of the first scene."""
        scene = self.t4.scene[0]
        by_token = {s.token: s for s in self.t4.sample}
        ordered, token = [], scene.first_sample_token
        while token:
            sample = by_token.get(token)
            if sample is None:
                break
            ordered.append(sample)
            token = sample.next
        if len(ordered) != len(self.t4.sample):
            # Fall back to timestamp ordering if the linked list is incomplete.
            ordered = sorted(self.t4.sample, key=lambda s: s.timestamp)
        return ordered

    def _build_camera_frame(self, sample, channel: str, sample_index: int):
        token = sample.data.get(channel)
        if token is None:
            return None
        sd = self.t4.get("sample_data", token)
        if not sd.is_valid:
            return None

        cs = self.t4.get("calibrated_sensor", sd.calibrated_sensor_token)
        if cs.camera_intrinsic is None or len(cs.camera_intrinsic) == 0:
            return None
        ego = self.t4.get("ego_pose", sd.ego_pose_token)

        cam2ego = _transform_matrix(cs.translation, cs.rotation)
        ego2world = _transform_matrix(ego.translation, ego.rotation)
        camtoworld = ego2world @ cam2ego

        K = np.asarray(cs.camera_intrinsic, dtype=np.float64).reshape(3, 3).copy()
        width, height = int(sd.width), int(sd.height)
        if self.downscale > 1:
            width //= self.downscale
            height //= self.downscale
            K[:2] /= self.downscale

        return CameraFrame(
            image_path=os.path.join(self.data_root, sd.filename),
            K=K,
            camtoworld=camtoworld,
            width=width,
            height=height,
            channel=channel,
            timestamp=sd.timestamp,
            sample_index=sample_index,
        )

    # -- lidar -------------------------------------------------------------------

    def _category_name(self, ann) -> Optional[str]:
        """Lowercased category of an annotation, or None if it cannot be resolved."""
        name = getattr(ann, "category_name", None)
        if name:
            return name.lower()
        try:
            instance = self.t4.get("instance", ann.instance_token)
            return self.t4.get_semantic_label(instance.category_token).name.lower()
        except Exception:
            return None

    def _dynamic_boxes(self, sample) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Dynamic 3D boxes of a sample as (center, half_size, rotation) in world frame."""
        boxes = []
        for ann_token in sample.ann_3ds:
            ann = self.t4.get("sample_annotation", ann_token)
            label = self._category_name(ann)
            # T4 only annotates movable categories, so an unresolvable label (some
            # exporters emit dangling category tokens) is treated as dynamic.
            if label is not None and not any(k in label for k in DYNAMIC_KEYWORDS):
                continue
            # T4 stores size as (width, length, height) with the box in world frame.
            size = np.asarray(ann.size, dtype=np.float64)
            half = np.array([size[1], size[0], size[2]], dtype=np.float64) / 2.0
            boxes.append(
                (
                    np.asarray(ann.translation, dtype=np.float64),
                    half,
                    ann.rotation.rotation_matrix,
                )
            )
        return boxes

    def _accumulate_lidar(
        self, samples: Sequence, max_points: int, exclude_dynamic: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        from t4_devkit.dataclass import LidarPointCloud

        chunks = []
        for sample in samples:
            token = sample.data.get(self.lidar_channel)
            if token is None:
                continue
            sd = self.t4.get("sample_data", token)
            path = os.path.join(self.data_root, sd.filename)
            if not os.path.exists(path):
                continue

            pc = LidarPointCloud.from_file(path)
            xyz = np.asarray(pc.points[:3], dtype=np.float64).T  # [N, 3] sensor frame

            cs = self.t4.get("calibrated_sensor", sd.calibrated_sensor_token)
            ego = self.t4.get("ego_pose", sd.ego_pose_token)
            lidar2world = _transform_matrix(ego.translation, ego.rotation) @ _transform_matrix(
                cs.translation, cs.rotation
            )
            xyz = xyz @ lidar2world[:3, :3].T + lidar2world[:3, 3]

            if exclude_dynamic:
                keep = np.ones(len(xyz), dtype=bool)
                for center, half, rot in self._dynamic_boxes(sample):
                    local = (xyz - center) @ rot  # world -> box frame
                    inside = np.all(np.abs(local) <= half, axis=1)
                    keep &= ~inside
                xyz = xyz[keep]

            chunks.append(xyz - self.scene_center)

        if not chunks:
            raise RuntimeError(f"No lidar sweeps found in {self.data_root}")

        points = np.concatenate(chunks, axis=0)
        if len(points) > max_points:
            idx = np.random.default_rng(0).choice(len(points), max_points, replace=False)
            points = points[idx]

        # Lidar carries no color; mid-gray is the standard neutral init for 3DGS.
        rgb = np.full((len(points), 3), 0.5, dtype=np.float32)
        return points.astype(np.float32), rgb


class T4Dataset(Dataset):
    """Torch dataset over the camera frames of a :class:`T4Parser`."""

    def __init__(self, parser: T4Parser, split: str = "train", test_every: int = 8):
        self.parser = parser
        indices = np.arange(len(parser.frames))
        if test_every > 0:
            # Hold out whole samples (every Nth timestamp, all of its cameras). Striding
            # the flat frame list instead would put a val frame in the same sample as its
            # own training views — near-identical viewpoints, so the metric would measure
            # interpolation rather than novel views.
            sample_index = np.array([f.sample_index for f in parser.frames])
            is_val = (sample_index % test_every) == 0
            indices = indices[is_val if split == "val" else ~is_val]
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        import imageio.v2 as imageio
        from PIL import Image

        frame = self.parser.frames[self.indices[item]]
        image = imageio.imread(frame.image_path)
        if image.shape[1] != frame.width or image.shape[0] != frame.height:
            image = np.asarray(
                Image.fromarray(image).resize((frame.width, frame.height), Image.BILINEAR)
            )
        # imageio returns a read-only view; copy so torch can wrap it safely.
        image = np.array(image[..., :3], dtype=np.uint8, copy=True)

        return {
            "image": torch.from_numpy(image).float(),
            "K": torch.from_numpy(frame.K).float(),
            "camtoworld": torch.from_numpy(frame.camtoworld).float(),
            "image_id": torch.tensor(int(self.indices[item])),
        }
