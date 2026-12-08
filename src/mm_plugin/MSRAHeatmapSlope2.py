import logging
import os
from datetime import datetime, timezone
from typing import Optional, Tuple
import numpy as np
from matplotlib import pyplot as plt
from lry_runtime.engine.models.pose.registry import KEYPOINT_CODECS
from .base import BaseKeypointCodec
from scipy.ndimage import gaussian_filter
from lry_runtime.engine.models.pose.codecs.utils.post_processing import gaussian_blur
from .utils.gaussian_heatmap import generate_gaussian_heatmaps, generate_unbiased_gaussian_heatmaps
from .utils.post_processing import get_heatmap_maximum
from .utils.refinement import refine_keypoints, refine_keypoints_dark, refine_keypoints_mod
from typing import Optional, Tuple
import numpy as np
from lry_runtime.engine.models.pose.registry import KEYPOINT_CODECS
from .base import BaseKeypointCodec
from .utils.gaussian_heatmap import generate_gaussian_heatmaps, generate_unbiased_gaussian_heatmaps
from .utils.post_processing import get_heatmap_maximum
from .utils.refinement import refine_keypoints, refine_keypoints_dark
logger = logging.getLogger(__name__)
@KEYPOINT_CODECS.register_module()
class MSRAHeatmapSlope(BaseKeypointCodec):
    """Represent keypoints as heatmaps via "MSRA" approach. See the paper:
    `Simple Baselines for Human Pose Estimation and Tracking`_ by Xiao et al
    (2018) for details.

    Note:

        - instance number: N
        - keypoint number: K
        - keypoint dimension: D
        - image size: [w, h]
        - heatmap size: [W, H]

    Encoded:

        - heatmaps (np.ndarray): The generated heatmap in shape (K, H, W)
            where [W, H] is the `heatmap_size`
        - keypoint_weights (np.ndarray): The target weights in shape (N, K)

    Args:
        input_size (tuple): Image size in [w, h]
        heatmap_size (tuple): Heatmap size in [W, H]
        sigma (float): The sigma value of the Gaussian heatmap
        unbiased (bool): Whether use unbiased method (DarkPose) in ``'msra'``
            encoding. See `Dark Pose`_ for details. Defaults to ``False``
        blur_kernel_size (int): The Gaussian blur kernel size of the heatmap
            modulation in DarkPose. The kernel size and sigma should follow
            the expirical formula :math:`sigma = 0.3*((ks-1)*0.5-1)+0.8`.
            Defaults to 11

    .. _`Simple Baselines for Human Pose Estimation and Tracking`:
        https://arxiv.org/abs/1804.06208
    .. _`Dark Pose`: https://arxiv.org/abs/1910.06278
    """
    label_mapping_table = dict(keypoint_weights='keypoint_weights')
    field_mapping_table = dict(heatmaps='heatmaps')

    def __init__(self, input_size: Tuple[int, int], heatmap_size: Tuple[int, int], sigma: float, unbiased: bool=False, blur_kernel_size: int=11) -> None:
        super().__init__()
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.unbiased = unbiased
        self.blur_kernel_size = blur_kernel_size
        self.scale_factor = (np.array(input_size) / heatmap_size).astype(np.float32)

    def encode(self, keypoints: np.ndarray, keypoints_visible: Optional[np.ndarray]=None) -> dict:
        """Encode keypoints into heatmaps. Note that the original keypoint
        coordinates should be in the input image space.

        Args:
            keypoints (np.ndarray): Keypoint coordinates in shape (N, K, D)
            keypoints_visible (np.ndarray): Keypoint visibilities in shape
                (N, K)
        Returns:
            dict:
            - heatmaps (np.ndarray): The generated heatmap in shape
                (K, H, W) where [W, H] is the `heatmap_size`
            - keypoint_weights (np.ndarray): The target weights in shape
                (N, K)
        """
        if not keypoints.shape[0] == 1:
            raise AssertionError(f'{self.__class__.__name__} only support single-instance keypoint encoding')
        if keypoints_visible is None:
            keypoints_visible = np.ones(keypoints.shape[:2], dtype=np.float32)
        if self.unbiased:
            heatmaps, keypoint_weights = generate_unbiased_gaussian_heatmaps(heatmap_size=self.heatmap_size, keypoints=keypoints / self.scale_factor, keypoints_visible=keypoints_visible, sigma=self.sigma)
        else:
            heatmaps, keypoint_weights = generate_gaussian_heatmaps(heatmap_size=self.heatmap_size, keypoints=keypoints / self.scale_factor, keypoints_visible=keypoints_visible, sigma=self.sigma)
        slopes = np.zeros((keypoints.shape[1], 2, 2), dtype=np.float32)
        connections = [(0, 3), (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2), (3, 0)]
        for idx, (i, j) in enumerate(connections):
            delta = keypoints[0, j, :2] - keypoints[0, i, :2]
            norm = np.linalg.norm(delta)
            if norm > 1e-06:
                delta /= norm
            slopes[idx // 2, idx % 2] = delta
        slopes = slopes.reshape(4, 2, 2)
        encoded = dict(heatmaps=heatmaps, keypoint_weights=keypoint_weights, slopes=slopes)
        return encoded

    def decode(self, encoded: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Decode keypoint coordinates from heatmaps. The decoded keypoint
        coordinates are in the input image space.

        Args:
            encoded (np.ndarray): Heatmaps in shape (K, H, W)

        Returns:
            tuple:
            - keypoints (np.ndarray): Decoded keypoint coordinates in shape
                (N, K, D)
            - scores (np.ndarray): The keypoint scores in shape (N, K). It
                usually represents the confidence of the keypoint prediction
        """
        heatmaps = encoded.copy()
        K, H, W = heatmaps.shape
        keypoints, scores = get_heatmap_maximum(heatmaps)
        keypoints, scores = (keypoints[None], scores[None])
        if self.unbiased:
            keypoints = refine_keypoints_dark(keypoints, heatmaps, blur_kernel_size=self.blur_kernel_size)
        else:
            keypoints = refine_keypoints(keypoints, heatmaps)
        keypoints = keypoints * self.scale_factor
        return (keypoints, scores)
@KEYPOINT_CODECS.register_module()
class MSRAHeatmapSlope2(BaseKeypointCodec):
    """Represent keypoints as heatmaps via "MSRA" approach. See the paper:
    `Simple Baselines for Human Pose Estimation and Tracking`_ by Xiao et al
    (2018) for details.

    Note:

        - instance number: N
        - keypoint number: K
        - keypoint dimension: D
        - image size: [w, h]
        - heatmap size: [W, H]

    Encoded:

        - heatmaps (np.ndarray): The generated heatmap in shape (K, H, W)
            where [W, H] is the `heatmap_size`
        - keypoint_weights (np.ndarray): The target weights in shape (N, K)

    Args:
        input_size (tuple): Image size in [w, h]
        heatmap_size (tuple): Heatmap size in [W, H]
        sigma (float): The sigma value of the Gaussian heatmap
        unbiased (bool): Whether use unbiased method (DarkPose) in ``'msra'``
            encoding. See `Dark Pose`_ for details. Defaults to ``False``
        blur_kernel_size (int): The Gaussian blur kernel size of the heatmap
            modulation in DarkPose. The kernel size and sigma should follow
            the expirical formula :math:`sigma = 0.3*((ks-1)*0.5-1)+0.8`.
            Defaults to 11
    """
    label_mapping_table = dict(keypoint_weights='keypoint_weights')
    field_mapping_table = dict(heatmaps='heatmaps')

    def __init__(self, input_size: Tuple[int, int], heatmap_size: Tuple[int, int], sigma: float, unbiased: bool=False, blur_kernel_size: int=11) -> None:
        super().__init__()
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.unbiased = unbiased
        self.blur_kernel_size = blur_kernel_size
        self.scale_factor = (np.array(input_size) / heatmap_size).astype(np.float32)
        heatmap_size_x, heatmap_size_y = self.heatmap_size
        x = np.linspace(0, heatmap_size_x - 1, heatmap_size_x)
        y = np.linspace(0, heatmap_size_y - 1, heatmap_size_y)
        self.x_mesh, self.y_mesh = np.meshgrid(x, y)
        self.cnt = 0

    def encode(self, keypoints: np.ndarray, keypoints_visible: Optional[np.ndarray]=None) -> dict:
        """Encode keypoints into heatmaps. Note that the original keypoint
        coordinates should be in the input image space.

        Args:
            keypoints (np.ndarray): Keypoint coordinates in shape (N, K, D)
            keypoints_visible (np.ndarray): Keypoint visibilities in shape
                (N, K)

        Returns:
            dict:
            - heatmaps (np.ndarray): The generated heatmap in shape
                (K, H, W) where [W, H] is the `heatmap_size`
            - keypoint_weights (np.ndarray): The target weights in shape
                (N, K)
        """
        if not keypoints.shape[0] == 1:
            raise AssertionError(f'{self.__class__.__name__} only support single-instance keypoint encoding')
        if keypoints_visible is None:
            logger.info('keypoints_visible is None')
            keypoints_visible = np.ones(keypoints.shape[:2], dtype=np.float32)
        N, K, _ = keypoints.shape
        W, H = self.heatmap_size
        keypoint_weights = keypoints_visible.copy()
        heatmaps = np.zeros((2 * K, H, W), dtype=np.float32)
        sigmas = (3, 1.5)
        sigma = 2
        angles = self.compute_angle(keypoints)
        radius = sigma * 3
        gaussian_size = 2 * radius + 1
        x = np.arange(0, gaussian_size, 1, dtype=np.float32)
        y = x[:, None]
        x0 = y0 = gaussian_size // 2
        for k in range(4):
            if keypoints_visible[0, k] < 0.5:
                continue
            kpt_heatmap = keypoints[0, k] / self.scale_factor
            mu = (kpt_heatmap + 0.5).astype(np.int64)
            left, top = (mu - radius).astype(np.int64)
            right, bottom = (mu + radius + 1).astype(np.int64)
            if any((left >= W, top >= H, right < 0, bottom < 0)):
                keypoint_weights[0, k] = 0
                continue
            tilt_angle = np.arctan2(angles[0, k, 1], angles[0, k, 0])
            heatmaps[2 * k] = self.generate_elliptical_gaussian_heatmap(kpt_heatmap, tilt_angle=tilt_angle)
            tilt_angle = np.arctan2(angles[0, k - 1, 1], angles[0, k - 1, 0])
            heatmaps[2 * k + 1] = self.generate_elliptical_gaussian_heatmap(kpt_heatmap, tilt_angle=tilt_angle)
        keypoint_weights = np.repeat(keypoint_weights, repeats=2, axis=1)
        encoded = dict(heatmaps=heatmaps, keypoint_weights=keypoint_weights)
        return encoded

    def decode(self, encoded: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode keypoint coordinates from heatmaps. The decoded keypoint
        coordinates are in the input image space.

        Args:
            encoded (np.ndarray): Heatmaps in shape (K, H, W)

        Returns:
            tuple:
            - keypoints (np.ndarray): Decoded keypoint coordinates in shape
                (N, K, D)
            - scores (np.ndarray): The keypoint scores in shape (N, K). It
                usually represents the confidence of the keypoint prediction
        """
        W, H = self.heatmap_size
        heatmaps = encoded.reshape(4, 2, H, W).sum(axis=1) / 2
        keypoints, scores = get_heatmap_maximum(heatmaps)
        keypoints, scores = (keypoints[None], scores[None])
        if self.unbiased:
            keypoints = refine_keypoints_dark(keypoints, heatmaps, blur_kernel_size=self.blur_kernel_size)
        else:
            keypoints = refine_keypoints(keypoints, heatmaps)
        keypoints = keypoints * self.scale_factor
        keypoints_repeated = np.repeat(keypoints, repeats=2, axis=1)
        keypoints_scaled = np.round(keypoints_repeated / self.scale_factor).astype(np.int32)
        N, H, W = encoded.shape
        slopes = []
        thetas = []
        r = 11
        for k in range(N):
            heat = encoded[k]
            x_c, y_c = keypoints_scaled[0][k]
            x0 = int(round(x_c))
            y0 = int(round(y_c))
            x1, x2 = (max(0, x0 - r), min(W, x0 + r + 1))
            y1, y2 = (max(0, y0 - r), min(H, y0 + r + 1))
            threshold = 0.05
            patch = heat[y1:y2, x1:x2].copy()
            patch[patch < threshold] = 0
            h_p, w_p = patch.shape
            yy, xx = np.meshgrid(np.arange(h_p), np.arange(w_p), indexing='ij')
            xv = xx + x1 - x_c
            yv = yy + y1 - y_c
            M00 = patch.sum() + 1e-08
            mu20 = (patch * xv ** 2).sum() / M00
            mu02 = (patch * yv ** 2).sum() / M00
            mu11 = (patch * (xv * yv)).sum() / M00
            theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
            thetas.append(theta)
            slopes.append(np.tan(theta))
        slopes = np.array(slopes)
        thetas = np.array(thetas)
        return (keypoints, scores, slopes)

    def generate_elliptical_gaussian_heatmap(self, center, sigma_x=3, sigma_y=1.5, tilt_angle=0):
        angle_rad = tilt_angle
        x_rotated = (self.x_mesh - center[0]) * np.cos(angle_rad) + (self.y_mesh - center[1]) * np.sin(angle_rad)
        y_rotated = -(self.x_mesh - center[0]) * np.sin(angle_rad) + (self.y_mesh - center[1]) * np.cos(angle_rad)
        heatmap = np.exp(-(x_rotated ** 2 / (2 * sigma_x ** 2) + y_rotated ** 2 / (2 * sigma_y ** 2)))
        return heatmap

    def compute_angle(self, keypoints):
        keypoints = np.concatenate((keypoints, keypoints[:, :1]), axis=1)
        diff_xy = keypoints[:, 1:] - keypoints[:, :-1]
        return diff_xy / np.linalg.norm(diff_xy, axis=-1)[:, :, None]

    def visualize_and_save_each_heatmap(self, heatmaps: np.ndarray, save_dir: str, keypoints: Optional[np.ndarray]=None):
        """
        分别将 heatmaps 的每一通道单独绘制并保存。

        Args:
            heatmaps (np.ndarray): 形状 (C, H, W) 的多通道热图
            keypoints (np.ndarray, optional): 形状 (1, K, 2) 的关键点，用于标记。
            save_dir (str): 保存目录前缀。
        """
        C, H, W = heatmaps.shape
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(save_dir, timestamp)
        os.makedirs(out_dir, exist_ok=True)
        vmax = float(heatmaps.max())
        for i in range(C):
            hm = heatmaps[i]
            plt.figure(figsize=(6, 6))
            plt.title(f'Heatmap Channel {i}', fontsize=12)
            plt.imshow(hm, cmap='viridis', vmin=0, vmax=vmax)
            plt.colorbar(fraction=0.046, pad=0.04)
            if keypoints is not None and i // 2 < keypoints.shape[1]:
                kp = keypoints[0, i // 2] / self.scale_factor
                plt.scatter(kp[0], kp[1], c='red', s=30, marker='x')
            plt.axis('off')
            save_path = os.path.join(out_dir, f'heatmap_{i:02d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
            plt.close()
        logger.info('Saved %d heatmaps to %s', C, out_dir)

    def visualize_and_save_heatmaps_with_slope(self, heatmaps: np.ndarray, save_dir: str, x_centroids: np.ndarray=None, y_centroids: np.ndarray=None, theta: np.ndarray=None):
        if heatmaps is None or heatmaps.size == 0:
            logger.warning('heatmaps is empty, skipping visualization.')
            return
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(save_dir, timestamp)
        os.makedirs(out_dir, exist_ok=True)
        num_keypoints = heatmaps.shape[0]
        for i in range(num_keypoints):
            heatmap = heatmaps[i]
            plt.imshow(heatmap, cmap='hot', interpolation='nearest')
            if x_centroids is not None and y_centroids is not None and (theta is not None):
                x_c, y_c = (x_centroids[i], y_centroids[i])
                angle = theta[i]
                length = 10
                dx = length * np.cos(angle)
                dy = length * np.sin(angle)
                plt.arrow(x_c, y_c, dx, dy, head_width=1.5, head_length=1.5, color='blue')
            plt.title(f'Heatmap {i}')
            plt.colorbar()
            save_path = os.path.join(out_dir, f'heatmap_{i}.png')
            plt.savefig(save_path)
            plt.close()

    @staticmethod
    def ellipse_axis_slope_single(heatmap, keypoint):
        """处理单张热图，返回 (slope, angle)。"""
        np.maximum(heatmap, 1e-10, heatmap)
        np.log(heatmap, heatmap)
        x, y = keypoint[:2].astype(int)
        H, W = heatmap.shape
        x = max(1, min(x, W - 2))
        y = max(1, min(y, H - 2))
        dxx = 0.25 * (heatmap[y, x + 2] - 2 * heatmap[y, x] + heatmap[y, x - 2])
        dyy = 0.25 * (heatmap[y + 2, x] - 2 * heatmap[y, x] + heatmap[y - 2, x])
        dxy = 0.25 * (heatmap[y + 1, x + 1] - heatmap[y - 1, x + 1] - heatmap[y + 1, x - 1] + heatmap[y - 1, x - 1])
        hessian = np.array([[dxx, dxy], [dxy, dyy]])
        if np.linalg.det(hessian) == 0:
            return (np.nan, np.nan)
        else:
            vals, vecs = np.linalg.eigh(hessian)
            e1 = vecs[:, np.argmax(vals)]
            slope = e1[1] / e1[0]
            angle = np.arctan2(e1[1], e1[0]) * 180.0 / np.pi
            return (slope, angle)

    def ellipse_axis_slope_N(self, keypoints: np.ndarray, encoded: np.ndarray, blur=3):
        """
        批处理接口，支持 (N, H, W) 输入。
        返回 slopes, angles，均为 shape (N,)。
        """
        heatmaps = gaussian_blur(encoded.copy(), blur)
        if heatmaps.ndim != 3:
            raise ValueError(f'Expect heatmaps.ndim==3, got {heatmaps.ndim}')
        N = heatmaps.shape[0]
        slopes = np.empty(N, dtype=float)
        angles = np.empty(N, dtype=float)
        for i in range(N):
            slopes[i], angles[i] = self.ellipse_axis_slope_single(heatmaps[i], keypoints[0][int(i / 2)])
        return (slopes, angles)
@KEYPOINT_CODECS.register_module()
class MSRAHeatmapSlopeLargeHeatmaps(BaseKeypointCodec):
    """Represent keypoints as heatmaps via "MSRA" approach. See the paper:
    `Simple Baselines for Human Pose Estimation and Tracking`_ by Xiao et al
    (2018) for details.

    Note:

        - instance number: N
        - keypoint number: K
        - keypoint dimension: D
        - image size: [w, h]
        - heatmap size: [W, H]

    Encoded:

        - heatmaps (np.ndarray): The generated heatmap in shape (K, H, W)
            where [W, H] is the `heatmap_size`
        - keypoint_weights (np.ndarray): The target weights in shape (N, K)

    Args:
        input_size (tuple): Image size in [w, h]
        heatmap_size (tuple): Heatmap size in [W, H]
        sigma (float): The sigma value of the Gaussian heatmap
        unbiased (bool): Whether use unbiased method (DarkPose) in ``'msra'``
            encoding. See `Dark Pose`_ for details. Defaults to ``False``
        blur_kernel_size (int): The Gaussian blur kernel size of the heatmap
            modulation in DarkPose. The kernel size and sigma should follow
            the expirical formula :math:`sigma = 0.3*((ks-1)*0.5-1)+0.8`.
            Defaults to 11

    .. _`Simple Baselines for Human Pose Estimation and Tracking`:
        https://arxiv.org/abs/1804.06208
    .. _`Dark Pose`: https://arxiv.org/abs/1910.06278
    """
    label_mapping_table = dict(keypoint_weights='keypoint_weights')
    field_mapping_table = dict(heatmaps='heatmaps')

    def __init__(self, input_size: Tuple[int, int], heatmap_size: Tuple[int, int], sigma: float, unbiased: bool=False, blur_kernel_size: int=11) -> None:
        super().__init__()
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.unbiased = unbiased
        self.blur_kernel_size = blur_kernel_size
        self.scale_factor = (np.array(input_size) / heatmap_size).astype(np.float32)
        size_x, size_y = self.heatmap_size
        x = np.linspace(0, size_x - 1, size_x)
        y = np.linspace(0, size_y - 1, size_y)
        self.x_mesh, self.y_mesh = np.meshgrid(x, y)
        self.cnt = 0

    def encode(self, keypoints: np.ndarray, keypoints_visible: Optional[np.ndarray]=None) -> dict:
        """Encode keypoints into heatmaps. Note that the original keypoint
        coordinates should be in the input image space.

        Args:
            keypoints (np.ndarray): Keypoint coordinates in shape (N, K, D)
            keypoints_visible (np.ndarray): Keypoint visibilities in shape
                (N, K)

        Returns:
            dict:
            - heatmaps (np.ndarray): The generated heatmap in shape
                (K, H, W) where [W, H] is the `heatmap_size`
            - keypoint_weights (np.ndarray): The target weights in shape
                (N, K)
        """
        if not keypoints.shape[0] == 1:
            raise AssertionError(f'{self.__class__.__name__} only support single-instance keypoint encoding')
        if keypoints_visible is None:
            logger.info('keypoints_visible is None')
            keypoints_visible = np.ones(keypoints.shape[:2], dtype=np.float32)
        N, K, _ = keypoints.shape
        W, H = self.heatmap_size
        keypoint_weights = keypoints_visible.copy()
        heatmaps = np.zeros((2 * K, H, W), dtype=np.float32)
        sigmas = (4, 2)
        sigma = 2
        angles = self.compute_angle(keypoints)
        radius = sigma * 3
        gaussian_size = 2 * radius + 1
        x = np.arange(0, gaussian_size, 1, dtype=np.float32)
        y = x[:, None]
        x0 = y0 = gaussian_size // 2
        for k in range(4):
            if keypoints_visible[0, k] < 0.5:
                continue
            kpt_heatmap = keypoints[0, k] / self.scale_factor
            mu = (kpt_heatmap + 0.5).astype(np.int64)
            left, top = (mu - radius).astype(np.int64)
            right, bottom = (mu + radius + 1).astype(np.int64)
            if any((left >= W, top >= H, right < 0, bottom < 0)):
                keypoint_weights[0, k] = 0
                continue
            tilt_angle = np.arctan2(angles[0, k, 1], angles[0, k, 0])
            heatmaps[2 * k] = self.generate_elliptical_gaussian_heatmap(kpt_heatmap, sigma_x=sigmas[0], sigma_y=sigmas[1], tilt_angle=tilt_angle)
            tilt_angle = np.arctan2(angles[0, k - 1, 1], angles[0, k - 1, 0])
            heatmaps[2 * k + 1] = self.generate_elliptical_gaussian_heatmap(kpt_heatmap, tilt_angle=tilt_angle)
        keypoint_weights = np.repeat(keypoint_weights, repeats=2, axis=1)
        encoded = dict(heatmaps=heatmaps, keypoint_weights=keypoint_weights)
        return encoded

    def decode(self, encoded: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode keypoint coordinates from heatmaps. The decoded keypoint
        coordinates are in the input image space.

        Args:
            encoded (np.ndarray): Heatmaps in shape (K, H, W)

        Returns:
            tuple:
            - keypoints (np.ndarray): Decoded keypoint coordinates in shape
                (N, K, D)
            - scores (np.ndarray): The keypoint scores in shape (N, K). It
                usually represents the confidence of the keypoint prediction
        """
        N, H, W = encoded.shape
        heatmaps = encoded.reshape(4, 2, H, W).sum(axis=1) / 2
        K, H, W = heatmaps.shape
        keypoints, scores = get_heatmap_maximum(heatmaps)
        keypoints, scores = (keypoints[None], scores[None])
        if self.unbiased:
            keypoints = refine_keypoints_dark(keypoints, heatmaps, blur_kernel_size=self.blur_kernel_size)
        else:
            keypoints = refine_keypoints(keypoints, heatmaps)
        keypoints = keypoints * self.scale_factor
        keypoints_repeated = np.repeat(keypoints, repeats=2, axis=1)
        keypoints_scaled = np.round(keypoints_repeated / self.scale_factor).astype(np.int32)
        slopes = []
        thetas = []
        r = 21
        for k in range(N):
            heat = encoded[k]
            x_c, y_c = keypoints_scaled[0][k]
            x0 = int(round(x_c))
            y0 = int(round(y_c))
            x1, x2 = (max(0, x0 - r), min(W, x0 + r + 1))
            y1, y2 = (max(0, y0 - r), min(H, y0 + r + 1))
            threshold = 0.1
            patch = heat[y1:y2, x1:x2].copy()
            patch[patch < threshold] = 0
            h_p, w_p = patch.shape
            yy, xx = np.meshgrid(np.arange(h_p), np.arange(w_p), indexing='ij')
            xv = xx + x1 - x_c
            yv = yy + y1 - y_c
            M00 = patch.sum() + 1e-08
            mu20 = (patch * xv ** 2).sum() / M00
            mu02 = (patch * yv ** 2).sum() / M00
            mu11 = (patch * (xv * yv)).sum() / M00
            theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
            thetas.append(theta)
            slopes.append(np.tan(theta))
        slopes = np.array(slopes)
        thetas = np.array(thetas)
        return (keypoints, scores, slopes)

    def generate_elliptical_gaussian_heatmap(self, center, sigma_x=3, sigma_y=1.5, tilt_angle=0):
        angle_rad = tilt_angle
        x_rotated = (self.x_mesh - center[0]) * np.cos(angle_rad) + (self.y_mesh - center[1]) * np.sin(angle_rad)
        y_rotated = -(self.x_mesh - center[0]) * np.sin(angle_rad) + (self.y_mesh - center[1]) * np.cos(angle_rad)
        heatmap = np.exp(-(x_rotated ** 2 / (2 * sigma_x ** 2) + y_rotated ** 2 / (2 * sigma_y ** 2)))
        return heatmap

    def compute_angle(self, keypoints):
        keypoints = np.concatenate((keypoints, keypoints[:, :1]), axis=1)
        diff_xy = keypoints[:, 1:] - keypoints[:, :-1]
        return diff_xy / np.linalg.norm(diff_xy, axis=-1)[:, :, None]

    def visualize_and_save_each_heatmap(self, heatmaps: np.ndarray, save_dir: str, keypoints: Optional[np.ndarray]=None):
        """
        分别将 heatmaps 的每一通道单独绘制并保存。

        Args:
            heatmaps (np.ndarray): 形状 (C, H, W) 的多通道热图
            keypoints (np.ndarray, optional): 形状 (1, K, 2) 的关键点，用于标记。
            save_dir (str): 保存目录前缀。
        """
        C, H, W = heatmaps.shape
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(save_dir, timestamp)
        os.makedirs(out_dir, exist_ok=True)
        vmax = float(heatmaps.max())
        for i in range(C):
            hm = heatmaps[i]
            plt.figure(figsize=(6, 6))
            plt.title(f'Heatmap Channel {i}', fontsize=12)
            plt.imshow(hm, cmap='viridis', vmin=0, vmax=vmax)
            plt.colorbar(fraction=0.046, pad=0.04)
            if keypoints is not None and i // 2 < keypoints.shape[1]:
                kp = keypoints[0, i // 2] / self.scale_factor
                plt.scatter(kp[0], kp[1], c='red', s=30, marker='x')
            plt.axis('off')
            save_path = os.path.join(out_dir, f'heatmap_{i:02d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
            plt.close()
        logger.info('Saved %d heatmaps to %s', C, out_dir)

    def visualize_and_save_heatmaps_with_slope(self, heatmaps: np.ndarray, save_dir: str, x_centroids: np.ndarray=None, y_centroids: np.ndarray=None, theta: np.ndarray=None):
        if heatmaps is None or heatmaps.size == 0:
            logger.warning('heatmaps is empty, skipping visualization.')
            return
        os.makedirs(save_dir, exist_ok=True)
        num_keypoints = heatmaps.shape[0]
        for i in range(num_keypoints):
            heatmap = heatmaps[i]
            plt.imshow(heatmap, cmap='hot', interpolation='nearest')
            if x_centroids is not None and y_centroids is not None and (theta is not None):
                x_c, y_c = (x_centroids[i], y_centroids[i])
                angle = theta[i]
                length = 10
                dx = length * np.cos(angle)
                dy = length * np.sin(angle)
                plt.arrow(x_c, y_c, dx, dy, head_width=1.5, head_length=1.5)
            plt.title(f'Heatmap {i}')
            plt.colorbar()
            save_path = os.path.join(save_dir, f'heatmap_{i}.png')
            plt.savefig(save_path)
            plt.close()

    @staticmethod
    def ellipse_axis_slope_single(heatmap, keypoint):
        """处理单张热图，返回 (slope, angle)。"""
        np.maximum(heatmap, 1e-10, heatmap)
        np.log(heatmap, heatmap)
        x, y = keypoint[:2].astype(int)
        H, W = heatmap.shape
        x = max(1, min(x, W - 2))
        y = max(1, min(y, H - 2))
        dxx = 0.25 * (heatmap[y, x + 2] - 2 * heatmap[y, x] + heatmap[y, x - 2])
        dyy = 0.25 * (heatmap[y + 2, x] - 2 * heatmap[y, x] + heatmap[y - 2, x])
        dxy = 0.25 * (heatmap[y + 1, x + 1] - heatmap[y - 1, x + 1] - heatmap[y + 1, x - 1] + heatmap[y - 1, x - 1])
        hessian = np.array([[dxx, dxy], [dxy, dyy]])
        if np.linalg.det(hessian) == 0:
            return (np.nan, np.nan)
        else:
            vals, vecs = np.linalg.eigh(hessian)
            e1 = vecs[:, np.argmax(vals)]
            slope = e1[1] / e1[0]
            angle = np.arctan2(e1[1], e1[0]) * 180.0 / np.pi
            return (slope, angle)

    def ellipse_axis_slope_N(self, keypoints: np.ndarray, heatmaps: np.ndarray, blur=3):
        """
        批处理接口，支持 (N, H, W) 输入。
        返回 slopes, angles，均为 shape (N,)。
        """
        heatmaps = gaussian_blur(heatmaps, blur)
        if heatmaps.ndim != 3:
            raise ValueError(f'Expect heatmaps.ndim==3, got {heatmaps.ndim}')
        N = heatmaps.shape[0]
        slopes = np.empty(N, dtype=float)
        angles = np.empty(N, dtype=float)
        for i in range(N):
            slopes[i], angles[i] = self.ellipse_axis_slope_single(heatmaps[i], keypoints[0][int(i / 2)])
        return (slopes, angles)
@KEYPOINT_CODECS.register_module()
class EllipticalHeatmapLrySlope(BaseKeypointCodec):
    label_mapping_table = dict(keypoint_weights='keypoint_weights')
    field_mapping_table = dict(heatmaps='heatmaps')

    def __init__(self, input_size: Tuple[int, int], heatmap_size: Tuple[int, int], sigma: float, unbiased: bool=False, blur_kernel_size: int=11) -> None:
        super().__init__()
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.unbiased = unbiased
        self.blur_kernel_size = blur_kernel_size
        self.scale_factor = (np.array(input_size) / heatmap_size).astype(np.float32)
        size_x, size_y = self.heatmap_size
        x = np.linspace(0, size_x - 1, size_x)
        y = np.linspace(0, size_y - 1, size_y)
        self.x_mesh, self.y_mesh = np.meshgrid(x, y)
        self.cnt = 0

    def generate_elliptical_gaussian_heatmap(self, center, sigma_x=6, sigma_y=2, tilt_angle=0):
        angle_rad = tilt_angle
        x_rotated = (self.x_mesh - center[0]) * np.cos(angle_rad) + (self.y_mesh - center[1]) * np.sin(angle_rad)
        y_rotated = -(self.x_mesh - center[0]) * np.sin(angle_rad) + (self.y_mesh - center[1]) * np.cos(angle_rad)
        heatmap = np.exp(-(x_rotated ** 2 / (2 * sigma_x ** 2) + y_rotated ** 2 / (2 * sigma_y ** 2)))
        return heatmap

    def compute_angle(self, keypoints):
        keypoints = np.concatenate((keypoints, keypoints[:, :1]), axis=1)
        diff_xy = keypoints[:, 1:] - keypoints[:, :-1]
        return diff_xy / np.linalg.norm(diff_xy, axis=-1)[:, :, None]

    def encode(self, keypoints: np.ndarray, keypoints_visible: Optional[np.ndarray]=None) -> dict:
        """Encode keypoints into heatmaps. Note that the original keypoint
        coordinates should be in the input image space.

        Args:
            keypoints (np.ndarray): Keypoint coordinates in shape (N, K, D)
            keypoints_visible (np.ndarray): Keypoint visibilities in shape
                (N, K)

        Returns:
            dict:
            - heatmaps (np.ndarray): The generated heatmap in shape
                (K, H, W) where [W, H] is the `heatmap_size`
            - keypoint_weights (np.ndarray): The target weights in shape
                (N, K)
        """
        if not keypoints.shape[0] == 1:
            raise AssertionError(f'{self.__class__.__name__} only support single-instance keypoint encoding')
        if keypoints_visible is None:
            keypoints_visible = np.ones(keypoints.shape[:2], dtype=np.float32)
        N, K, _ = keypoints.shape
        W, H = self.heatmap_size
        heatmaps = np.zeros((K, H, W), dtype=np.float32)
        keypoint_weights = keypoints_visible.copy()
        for _ in range(4, K):
            heatmaps[4:], _ = generate_gaussian_heatmaps(heatmap_size=self.heatmap_size, keypoints=keypoints[:, 4:] / self.scale_factor, keypoints_visible=keypoints_visible, sigma=self.sigma)
        angles = self.compute_angle(keypoints[:, 4:])
        for k in range(4):
            tilt_angle = np.arctan2(angles[0, k, 1], angles[0, k, 0])
            heatmaps[k] = self.generate_elliptical_gaussian_heatmap(keypoints[0, k] / self.scale_factor, tilt_angle=tilt_angle)
        encoded = dict(heatmaps=heatmaps, keypoint_weights=keypoint_weights)
        return encoded

    def decode(self, encoded: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode keypoint coordinates from heatmaps. The decoded keypoint
        coordinates are in the input image space.

        Args:
            encoded (np.ndarray): Heatmaps in shape (K, H, W)

        Returns:
            tuple:
            - keypoints (np.ndarray): Decoded keypoint coordinates in shape
                (N, K, D)
            - scores (np.ndarray): The keypoint scores in shape (N, K). It
                usually represents the confidence of the keypoint prediction
        """
        heatmaps = encoded.copy()
        K, H, W = heatmaps.shape
        keypoints, scores = get_heatmap_maximum(heatmaps)
        keypoints, scores = (keypoints[None], scores[None])
        if self.unbiased:
            keypoints = refine_keypoints_dark(keypoints, heatmaps, blur_kernel_size=self.blur_kernel_size)
        else:
            keypoints = refine_keypoints_mod(keypoints, heatmaps)
        keypoints = keypoints * self.scale_factor
        N, H, W = encoded.shape
        slopes = []
        thetas = []
        r = 21
        for k in range(4):
            heat = encoded[k]
            x_c, y_c = keypoints[0][k]
            x0 = int(round(x_c))
            y0 = int(round(y_c))
            x1, x2 = (max(0, x0 - r), min(W, x0 + r + 1))
            y1, y2 = (max(0, y0 - r), min(H, y0 + r + 1))
            threshold = 0.1
            patch = heat[y1:y2, x1:x2].copy()
            patch[patch < threshold] = 0
            h_p, w_p = patch.shape
            yy, xx = np.meshgrid(np.arange(h_p), np.arange(w_p), indexing='ij')
            xv = xx + x1 - x_c
            yv = yy + y1 - y_c
            M00 = patch.sum() + 1e-08
            mu20 = (patch * xv ** 2).sum() / M00
            mu02 = (patch * yv ** 2).sum() / M00
            mu11 = (patch * (xv * yv)).sum() / M00
            theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
            thetas.append(theta)
            slopes.append(np.tan(theta))
        slopes = np.array(slopes)
        thetas = np.array(thetas)
        return (keypoints, scores, slopes)
@KEYPOINT_CODECS.register_module()
class MSRAHeatmapSlopeMidPoints(BaseKeypointCodec):
    """Represent keypoints as heatmaps via "MSRA" approach. See the paper:
    `Simple Baselines for Human Pose Estimation and Tracking`_ by Xiao et al
    (2018) for details.

    Note:

        - instance number: N
        - keypoint number: K
        - keypoint dimension: D
        - image size: [w, h]
        - heatmap size: [W, H]

    Encoded:

        - heatmaps (np.ndarray): The generated heatmap in shape (K, H, W)
            where [W, H] is the `heatmap_size`
        - keypoint_weights (np.ndarray): The target weights in shape (N, K)

    Args:
        input_size (tuple): Image size in [w, h]
        heatmap_size (tuple): Heatmap size in [W, H]
        sigma (float): The sigma value of the Gaussian heatmap
        unbiased (bool): Whether use unbiased method (DarkPose) in ``'msra'``
            encoding. See `Dark Pose`_ for details. Defaults to ``False``
        blur_kernel_size (int): The Gaussian blur kernel size of the heatmap
            modulation in DarkPose. The kernel size and sigma should follow
            the expirical formula :math:`sigma = 0.3*((ks-1)*0.5-1)+0.8`.
            Defaults to 11

    .. _`Simple Baselines for Human Pose Estimation and Tracking`:
        https://arxiv.org/abs/1804.06208
    .. _`Dark Pose`: https://arxiv.org/abs/1910.06278
    """
    label_mapping_table = dict(keypoint_weights='keypoint_weights')
    field_mapping_table = dict(heatmaps='heatmaps')

    def __init__(self, input_size: Tuple[int, int], heatmap_size: Tuple[int, int], sigma: float, unbiased: bool=False, blur_kernel_size: int=11) -> None:
        super().__init__()
        self.input_size = input_size
        self.heatmap_size = heatmap_size
        self.sigma = sigma
        self.unbiased = unbiased
        self.blur_kernel_size = blur_kernel_size
        self.scale_factor = (np.array(input_size) / heatmap_size).astype(np.float32)
        size_x, size_y = self.heatmap_size
        x = np.linspace(0, size_x - 1, size_x)
        y = np.linspace(0, size_y - 1, size_y)
        self.x_mesh, self.y_mesh = np.meshgrid(x, y)
        self.cnt = 0

    def encode(self, keypoints: np.ndarray, keypoints_visible: Optional[np.ndarray]=None) -> dict:
        """Encode keypoints into heatmaps. Note that the original keypoint
        coordinates should be in the input image space.

        Args:
            keypoints (np.ndarray): Keypoint coordinates in shape (N, K, D)
            keypoints_visible (np.ndarray): Keypoint visibilities in shape
                (N, K)

        Returns:
            dict:
            - heatmaps (np.ndarray): The generated heatmap in shape
                (K, H, W) where [W, H] is the `heatmap_size`
            - keypoint_weights (np.ndarray): The target weights in shape
                (N, K)
        """
        if not keypoints.shape[0] == 1:
            raise AssertionError(f'{self.__class__.__name__} only support single-instance keypoint encoding')
        if keypoints_visible is None:
            logger.info('keypoints_visible is None')
            keypoints_visible = np.ones(keypoints.shape[:2], dtype=np.float32)
        N, K, _ = keypoints.shape
        W, H = self.heatmap_size
        keypoint_weights = keypoints_visible.copy()
        heatmaps = np.zeros((2 * K, H, W), dtype=np.float32)
        sigmas = (3, 1.5)
        sigma = 2
        angles = self.compute_angle(keypoints)
        radius = sigma * 3
        gaussian_size = 2 * radius + 1
        x = np.arange(0, gaussian_size, 1, dtype=np.float32)
        y = x[:, None]
        x0 = y0 = gaussian_size // 2
        for k in range(4):
            if keypoints_visible[0, k] < 0.5:
                continue
            kpt_heatmap = keypoints[0, k] / self.scale_factor
            mu = (kpt_heatmap + 0.5).astype(np.int64)
            left, top = (mu - radius).astype(np.int64)
            right, bottom = (mu + radius + 1).astype(np.int64)
            if any((left >= W, top >= H, right < 0, bottom < 0)):
                keypoint_weights[0, k] = 0
                continue
            tilt_angle = np.arctan2(angles[0, k, 1], angles[0, k, 0])
            heatmaps[2 * k] = self.generate_elliptical_gaussian_heatmap(kpt_heatmap, tilt_angle=tilt_angle)
            tilt_angle = np.arctan2(angles[0, k - 1, 1], angles[0, k - 1, 0])
            heatmaps[2 * k + 1] = self.generate_elliptical_gaussian_heatmap(kpt_heatmap, tilt_angle=tilt_angle)
        keypoint_weights = np.repeat(keypoint_weights, repeats=2, axis=1)
        encoded = dict(heatmaps=heatmaps, keypoint_weights=keypoint_weights)
        return encoded

    def decode(self, encoded: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode keypoint coordinates from heatmaps. The decoded keypoint
        coordinates are in the input image space.

        Args:
            encoded (np.ndarray): Heatmaps in shape (K, H, W)

        Returns:
            tuple:
            - keypoints (np.ndarray): Decoded keypoint coordinates in shape
                (N, K, D)
            - scores (np.ndarray): The keypoint scores in shape (N, K). It
                usually represents the confidence of the keypoint prediction
        """
        heatmaps = encoded.reshape(4, 2, 64, 48).sum(axis=1) / 2
        K, H, W = heatmaps.shape
        keypoints, scores = get_heatmap_maximum(heatmaps)
        keypoints, scores = (keypoints[None], scores[None])
        if self.unbiased:
            keypoints = refine_keypoints_dark(keypoints, heatmaps, blur_kernel_size=self.blur_kernel_size)
        else:
            keypoints = refine_keypoints(keypoints, heatmaps)
        keypoints = keypoints * self.scale_factor
        keypoints_repeated = np.repeat(keypoints, repeats=2, axis=1)
        keypoints_scaled = np.round(keypoints_repeated / self.scale_factor).astype(np.int32)
        N, H, W = encoded.shape
        slopes = []
        thetas = []
        r = 11
        for k in range(N):
            heat = encoded[k]
            x_c, y_c = keypoints_scaled[0][k]
            x0 = int(round(x_c))
            y0 = int(round(y_c))
            x1, x2 = (max(0, x0 - r), min(W, x0 + r + 1))
            y1, y2 = (max(0, y0 - r), min(H, y0 + r + 1))
            threshold = 0.05
            patch = heat[y1:y2, x1:x2].copy()
            patch[patch < threshold] = 0
            h_p, w_p = patch.shape
            yy, xx = np.meshgrid(np.arange(h_p), np.arange(w_p), indexing='ij')
            xv = xx + x1 - x_c
            yv = yy + y1 - y_c
            M00 = patch.sum() + 1e-08
            mu20 = (patch * xv ** 2).sum() / M00
            mu02 = (patch * yv ** 2).sum() / M00
            mu11 = (patch * (xv * yv)).sum() / M00
            theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)
            thetas.append(theta)
            slopes.append(np.tan(theta))
        slopes = np.array(slopes)
        thetas = np.array(thetas)
        return (keypoints, scores, slopes)

    def generate_elliptical_gaussian_heatmap(self, center, sigma_x=3, sigma_y=1.5, tilt_angle=0):
        angle_rad = tilt_angle
        x_rotated = (self.x_mesh - center[0]) * np.cos(angle_rad) + (self.y_mesh - center[1]) * np.sin(angle_rad)
        y_rotated = -(self.x_mesh - center[0]) * np.sin(angle_rad) + (self.y_mesh - center[1]) * np.cos(angle_rad)
        heatmap = np.exp(-(x_rotated ** 2 / (2 * sigma_x ** 2) + y_rotated ** 2 / (2 * sigma_y ** 2)))
        return heatmap

    def compute_angle(self, keypoints):
        keypoints = np.concatenate((keypoints, keypoints[:, :1]), axis=1)
        diff_xy = keypoints[:, 1:] - keypoints[:, :-1]
        return diff_xy / np.linalg.norm(diff_xy, axis=-1)[:, :, None]

    def visualize_and_save_each_heatmap(self, heatmaps: np.ndarray, save_dir: str, keypoints: Optional[np.ndarray]=None):
        """
        分别将 heatmaps 的每一通道单独绘制并保存。

        Args:
            heatmaps (np.ndarray): 形状 (C, H, W) 的多通道热图
            keypoints (np.ndarray, optional): 形状 (1, K, 2) 的关键点，用于标记。
            save_dir (str): 保存目录前缀。
        """
        C, H, W = heatmaps.shape
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(save_dir, timestamp)
        os.makedirs(out_dir, exist_ok=True)
        vmax = float(heatmaps.max())
        for i in range(C):
            hm = heatmaps[i]
            plt.figure(figsize=(6, 6))
            plt.title(f'Heatmap Channel {i}', fontsize=12)
            plt.imshow(hm, cmap='viridis', vmin=0, vmax=vmax)
            plt.colorbar(fraction=0.046, pad=0.04)
            if keypoints is not None and i // 2 < keypoints.shape[1]:
                kp = keypoints[0, i // 2] / self.scale_factor
                plt.scatter(kp[0], kp[1], c='red', s=30, marker='x')
            plt.axis('off')
            save_path = os.path.join(out_dir, f'heatmap_{i:02d}.png')
            plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
            plt.close()
        logger.info('Saved %d heatmaps to %s', C, out_dir)

    def visualize_and_save_heatmaps_with_slope(self, heatmaps: np.ndarray, save_dir: str, x_centroids: np.ndarray=None, y_centroids: np.ndarray=None, theta: np.ndarray=None):
        if heatmaps is None or heatmaps.size == 0:
            logger.warning('heatmaps is empty, skipping visualization.')
            return
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
        out_dir = os.path.join(save_dir, timestamp)
        os.makedirs(out_dir, exist_ok=True)
        num_keypoints = heatmaps.shape[0]
        for i in range(num_keypoints):
            heatmap = heatmaps[i]
            plt.imshow(heatmap, cmap='hot', interpolation='nearest')
            if x_centroids is not None and y_centroids is not None and (theta is not None):
                x_c, y_c = (x_centroids[i], y_centroids[i])
                angle = theta[i]
                length = 10
                dx = length * np.cos(angle)
                dy = length * np.sin(angle)
                plt.arrow(x_c, y_c, dx, dy, head_width=1.5, head_length=1.5, color='blue')
            plt.title(f'Heatmap {i}')
            plt.colorbar()
            save_path = os.path.join(out_dir, f'heatmap_{i}.png')
            plt.savefig(save_path)
            plt.close()

    @staticmethod
    def ellipse_axis_slope_single(heatmap, keypoint):
        """处理单张热图，返回 (slope, angle)。"""
        np.maximum(heatmap, 1e-10, heatmap)
        np.log(heatmap, heatmap)
        x, y = keypoint[:2].astype(int)
        H, W = heatmap.shape
        x = max(1, min(x, W - 2))
        y = max(1, min(y, H - 2))
        dxx = 0.25 * (heatmap[y, x + 2] - 2 * heatmap[y, x] + heatmap[y, x - 2])
        dyy = 0.25 * (heatmap[y + 2, x] - 2 * heatmap[y, x] + heatmap[y - 2, x])
        dxy = 0.25 * (heatmap[y + 1, x + 1] - heatmap[y - 1, x + 1] - heatmap[y + 1, x - 1] + heatmap[y - 1, x - 1])
        hessian = np.array([[dxx, dxy], [dxy, dyy]])
        if np.linalg.det(hessian) == 0:
            return (np.nan, np.nan)
        else:
            vals, vecs = np.linalg.eigh(hessian)
            e1 = vecs[:, np.argmax(vals)]
            slope = e1[1] / e1[0]
            angle = np.arctan2(e1[1], e1[0]) * 180.0 / np.pi
            return (slope, angle)

    def ellipse_axis_slope_N(self, keypoints: np.ndarray, encoded: np.ndarray, blur=3):
        """
        批处理接口，支持 (N, H, W) 输入。
        返回 slopes, angles，均为 shape (N,)。
        """
        heatmaps = gaussian_blur(encoded.copy(), blur)
        if heatmaps.ndim != 3:
            raise ValueError(f'Expect heatmaps.ndim==3, got {heatmaps.ndim}')
        N = heatmaps.shape[0]
        slopes = np.empty(N, dtype=float)
        angles = np.empty(N, dtype=float)
        for i in range(N):
            slopes[i], angles[i] = self.ellipse_axis_slope_single(heatmaps[i], keypoints[0][int(i / 2)])
        return (slopes, angles)
