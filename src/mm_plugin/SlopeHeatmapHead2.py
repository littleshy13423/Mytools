import logging
import warnings
from typing import Optional, Sequence, Tuple, Union, List
import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from lry_runtime.engine.models.pose.evaluation.functional import pose_pck_accuracy
from lry_runtime.engine.models.pose.models.utils.tta import flip_heatmaps
from lry_runtime.engine.models.pose.registry import KEYPOINT_CODECS, MODELS
from lry_runtime.engine.models.pose.utils.tensor_utils import to_numpy
from lry_runtime.engine.models.pose.utils.typing import ConfigType, Features, OptConfigType, OptSampleList, Predictions
import math
from ..base_head import BaseHead
import matplotlib.pyplot as plt
import os
from lry_runtime.engine.models.pose.utils.typing import Features, InstanceList, OptConfigType, OptSampleList, Predictions
from lry_runtime.engine.compat import InstanceData, PixelData, build_conv_layer, build_upsample_layer

logger = logging.getLogger(__name__)
OptIntSeq = Optional[Sequence[int]]
def _setup_heatmap_feature_layers(head, in_channels, out_channels, deconv_out_channels, deconv_kernel_sizes, conv_out_channels, conv_kernel_sizes, final_layer, conv_strides=None):
    """Build deconv/conv/final layers shared by heatmap head variants."""
    if deconv_out_channels:
        if deconv_kernel_sizes is None or len(deconv_out_channels) != len(deconv_kernel_sizes):
            raise ValueError(f'"deconv_out_channels" and "deconv_kernel_sizes" should be integer sequences with the same length. Got mismatched lengths {deconv_out_channels} and {deconv_kernel_sizes}')
        head.deconv_layers = head._make_deconv_layers(in_channels=in_channels, layer_out_channels=deconv_out_channels, layer_kernel_sizes=deconv_kernel_sizes)
        in_channels = deconv_out_channels[-1]
    else:
        head.deconv_layers = nn.Identity()
    if conv_out_channels:
        if conv_kernel_sizes is None or len(conv_out_channels) != len(conv_kernel_sizes):
            raise ValueError(f'"conv_out_channels" and "conv_kernel_sizes" should be integer sequences with the same length. Got mismatched lengths {conv_out_channels} and {conv_kernel_sizes}')
        if conv_strides is None:
            strides = [1] * len(conv_out_channels)
        else:
            if len(conv_strides) != len(conv_out_channels):
                raise ValueError(f'"conv_strides" should have the same length as "conv_out_channels". Got {len(conv_strides)} vs {len(conv_out_channels)}')
            strides = conv_strides
        make_conv = head._make_conv_layers
        if 'layer_strides' in make_conv.__code__.co_varnames:
            head.conv_layers = make_conv(in_channels=in_channels, layer_out_channels=conv_out_channels, layer_kernel_sizes=conv_kernel_sizes, layer_strides=strides)
        else:
            head.conv_layers = make_conv(in_channels=in_channels, layer_out_channels=conv_out_channels, layer_kernel_sizes=conv_kernel_sizes)
        in_channels = conv_out_channels[-1]
    else:
        head.conv_layers = nn.Identity()
    if final_layer is not None:
        cfg = dict(type='Conv2d', in_channels=in_channels, out_channels=out_channels, kernel_size=1)
        cfg.update(final_layer)
        head.final_layer = build_conv_layer(cfg)
    else:
        head.final_layer = nn.Identity()
    return in_channels
@MODELS.register_module()
class SlopeHeatmapHead(BaseHead):
    """Multi-task top-down heatmap head. This head is composed of a few deconvolutional layers followed by
    a convolutional layer to generate heatmaps from low-resolution feature maps, specifically designed
    for multi-task learning.

    Args:
        in_channels (int): Number of channels in the input feature map
        out_channels (Sequence[int]): List of numbers of channels in the output heatmaps for each task
        deconv_out_channels (Sequence[int], optional): The output channel number of each deconv layer. Defaults to ``(256, 256, 256)``
        deconv_kernel_sizes (Sequence[int | tuple], optional): The kernel size of each deconv layer. Defaults to ``(4, 4, 4)``
        conv_out_channels (Sequence[int], optional): The output channel number of each intermediate conv layer. Defaults to ``None``
        conv_kernel_sizes (Sequence[int | tuple], optional): The kernel size of each intermediate conv layer. Defaults to ``None``
        final_layer (dict): Arguments of the final Conv2d layer. Defaults to ``dict(kernel_size=1)``
        loss (Config): Config of the keypoint loss. Defaults to use :class:`KeypointMSELoss`
        decoder (Config, optional): The decoder config that controls decoding keypoint coordinates from the network output. Defaults to ``None``
        init_cfg (Config, optional): Config to control the initialization. Defaults to ``None``
    """
    _version = 2

    def __init__(self, in_channels: Union[int, Sequence[int]], out_channels: int, deconv_out_channels: OptIntSeq=(256, 256, 256), deconv_kernel_sizes: OptIntSeq=(4, 4, 4), conv_out_channels: OptIntSeq=None, conv_kernel_sizes: OptIntSeq=None, final_layer: dict=None, loss: ConfigType=None, decoder: OptConfigType=None, init_cfg: OptConfigType=None):
        if final_layer is None:
            final_layer = dict(kernel_size=1)
        if loss is None:
            loss = dict(type='KeypointMSELoss', use_target_weight=True)
        if init_cfg is None:
            init_cfg = self.default_init_cfg
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.loss_module = MODELS.build(loss)
        self.task_loss_weights = torch.ones(2, requires_grad=True)
        self.task_loss_weights_const = [1, 0.002]
        if decoder is not None:
            self.decoder = KEYPOINT_CODECS.build(decoder)
        else:
            self.decoder = None
        _setup_heatmap_feature_layers(self, in_channels, out_channels, deconv_out_channels, deconv_kernel_sizes, conv_out_channels, conv_kernel_sizes, final_layer)
        self._register_load_state_dict_pre_hook(self._load_state_dict_pre_hook)

    def _make_conv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create convolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            padding = (kernel_size - 1) // 2
            cfg = dict(type='Conv2d', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=padding)
            layers.append(build_conv_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _make_deconv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create deconvolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            if kernel_size == 4:
                padding = 1
                output_padding = 0
            elif kernel_size == 3:
                padding = 1
                output_padding = 1
            elif kernel_size == 2:
                padding = 0
                output_padding = 0
            else:
                raise ValueError(f'Unsupported kernel size {kernel_size} fordeconvlutional layers in {self.__class__.__name__}')
            cfg = dict(type='deconv', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=2, padding=padding, output_padding=output_padding, bias=False)
            layers.append(build_upsample_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    @property
    def default_init_cfg(self):
        init_cfg = [dict(type='Normal', layer=['Conv2d', 'ConvTranspose2d'], std=0.001), dict(type='Constant', layer='BatchNorm2d', val=1)]
        return init_cfg

    def forward(self, feats: Tuple[Tensor]) -> Tuple[Tensor, Tensor]:
        """Forward the network. The input is multi scale feature maps and the
        output is the heatmap.

        Args:
            feats (Tuple[Tensor]): Multi scale feature maps.

        Returns:
            Tensor: output heatmap.
        """
        x = feats[-1]
        heatmap = self.deconv_layers(x)
        heatmap = self.conv_layers(heatmap)
        heatmap = self.final_layer(heatmap)
        conv_cfg_1 = dict(type='Conv2d', in_channels=512, out_channels=16, kernel_size=4, stride=2, padding=1, bias=False)
        conv_cfg_2 = dict(type='Conv2d', in_channels=16, out_channels=4, kernel_size=3, stride=2, padding=1, bias=False)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        conv_layer_1 = build_conv_layer(conv_cfg_1).to(device)
        conv_layer_2 = build_conv_layer(conv_cfg_2).to(device)
        slope = conv_layer_1(x)
        slope = nn.BatchNorm2d(num_features=16).to(device)(slope)
        slope = nn.ReLU(inplace=True)(slope)
        slope = conv_layer_2(slope)
        return (heatmap, slope)

    def predict(self, feats: Features, batch_data_samples: OptSampleList, test_cfg: ConfigType=None) -> Predictions:
        """Predict results from features.

        Args:
            feats (Tuple[Tensor] | List[Tuple[Tensor]]): The multi-stage
                features (or multiple multi-stage features in TTA)
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            test_cfg (dict): The runtime config for testing process. Defaults
                to {}

        Returns:
            Union[InstanceList | Tuple[InstanceList | PixelDataList]]: If
            ``test_cfg['output_heatmap']==True``, return both pose and heatmap
            prediction; otherwise only return the pose prediction.

            The pose prediction is a list of ``InstanceData``, each contains
            the following fields:

                - keypoints (np.ndarray): predicted keypoint coordinates in
                    shape (num_instances, K, D) where K is the keypoint number
                    and D is the keypoint dimension
                - keypoint_scores (np.ndarray): predicted keypoint scores in
                    shape (num_instances, K)

            The heatmap prediction is a list of ``PixelData``, each contains
            the following fields:

                - heatmaps (Tensor): The predicted heatmaps in shape (K, h, w)
        """
        if test_cfg is None:
            test_cfg = {}
        if test_cfg.get('flip_test', False):
            logger.info('start flipping test')
            if not (isinstance(feats, list) and len(feats) == 2):
                raise AssertionError('isinstance(feats, list) and len(feats) == 2')
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            _feats, _feats_flip = feats
            _batch_heatmaps, _batch_slopes = self.forward(_feats)
            _batch_heatmaps_flip, _batch_slopes_flip = flip_heatmaps(self.forward(_feats_flip), flip_mode=test_cfg.get('flip_mode', 'heatmap'), flip_indices=flip_indices, shift_heatmap=test_cfg.get('shift_heatmap', False))
            batch_heatmaps = (_batch_heatmaps + _batch_heatmaps_flip) * 0.5
            batch_slopes = (_batch_slopes - _batch_slopes_flip) * 0.5
        else:
            batch_heatmaps, batch_slopes = self.forward(feats)
        preds = self.decode(batch_heatmaps, batch_slopes=batch_slopes)
        if test_cfg.get('output_heatmaps', False):
            pred_fields = [PixelData(heatmaps=hm) for hm in batch_heatmaps.detach()]
            return (preds, pred_fields)
        else:
            return preds

    def loss(self, feats: Tuple[Tensor], batch_data_samples: OptSampleList, train_cfg: ConfigType=None) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            feats (Tuple[Tensor]): The multi-stage features
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            train_cfg (dict): The runtime config for training process.
                Defaults to {}

        Returns:
            dict: A dictionary of losses.
        """
        pred_fields, slope = self.forward(feats)
        gt_heatmaps = torch.stack([d.gt_fields.heatmaps for d in batch_data_samples])
        keypoint_weights = torch.cat([d.gt_instance_labels.keypoint_weights for d in batch_data_samples])
        losses = dict()
        heatmap_loss = self.loss_module(pred_fields, gt_heatmaps, keypoint_weights)
        gt_slopes = torch.stack([d.gt_slopes for d in batch_data_samples])
        batch_size, num_pts, num_dirs, dim = slope.shape
        slope_flat = slope.reshape(-1, dim)
        gt_flat = gt_slopes.reshape(-1, dim)
        target = torch.ones(slope_flat.shape[0], device=slope.device)
        cosine_loss_fn = nn.CosineEmbeddingLoss(reduction='none')
        cosine_loss = cosine_loss_fn(slope_flat, gt_flat, target)
        cosine_loss = cosine_loss.reshape(batch_size, num_pts, num_dirs)
        loss_per_point = cosine_loss.mean(dim=2)
        weighted_loss = loss_per_point * keypoint_weights
        final_slope_loss = weighted_loss.mean()
        loss = heatmap_loss * self.task_loss_weights_const[0] + final_slope_loss * self.task_loss_weights_const[1]
        losses.update(loss_kpt=loss)
        losses.update(loss_slope=final_slope_loss)
        losses.update(loss_heatmap=heatmap_loss)
        if train_cfg is None:
            train_cfg = {}
        if train_cfg.get('compute_acc', True):
            _, avg_acc, _ = pose_pck_accuracy(output=to_numpy(pred_fields), target=to_numpy(gt_heatmaps), mask=to_numpy(keypoint_weights) > 0)
            acc_pose = torch.tensor(avg_acc, device=gt_heatmaps.device)
            losses.update(acc_pose=acc_pose)
        return losses

    def _load_state_dict_pre_hook(self, state_dict, prefix, local_meta, *args, **kwargs):
        """A hook function to convert old-version state dict of
        :class:`TopdownHeatmapSimpleHead` (before MMPose v1.0.0) to a
        compatible format of :class:`HeatmapHead`.

        The hook will be automatically registered during initialization.
        """
        version = local_meta.get('version', None)
        if version and version >= self._version:
            return
        keys = list(state_dict.keys())
        for _k in keys:
            if not _k.startswith(prefix):
                continue
            v = state_dict.pop(_k)
            k = _k[len(prefix):]
            k_parts = k.split('.')
            if k_parts[0] == 'final_layer':
                if len(k_parts) == 3:
                    if not isinstance(self.conv_layers, nn.Sequential):
                        raise AssertionError('isinstance(self.conv_layers, nn.Sequential)')
                    idx = int(k_parts[1])
                    if idx < len(self.conv_layers):
                        k_new = 'conv_layers.' + '.'.join(k_parts[1:])
                    else:
                        k_new = 'final_layer.' + k_parts[2]
                else:
                    k_new = k
            else:
                k_new = k
            state_dict[prefix + k_new] = v

    def decode(self, batch_outputs: Union[Tensor, Tuple[Tensor]], **kwargs) -> InstanceList:
        """Decode keypoints from outputs.

        Args:
            batch_outputs (Tensor | Tuple[Tensor]): The network outputs of
                a data batch

        Returns:
            List[InstanceData]: A list of InstanceData, each contains the
            decoded pose information of the instances of one data sample.
        """
        batch_slopes = kwargs.get('batch_slopes')

        def _pack_and_call(args, func):
            if not isinstance(args, tuple):
                args = (args,)
            return func(*args)
        if self.decoder is None:
            raise RuntimeError(f'The decoder has not been set in {self.__class__.__name__}. Please set the decoder configs in the init parameters to enable head methods `head.predict()` and `head.decode()`')
        if self.decoder.support_batch_decoding:
            batch_keypoints, batch_scores = _pack_and_call(batch_outputs, self.decoder.batch_decode)
            if isinstance(batch_scores, tuple) and len(batch_scores) == 2:
                batch_scores, batch_visibility = batch_scores
            else:
                batch_visibility = [None] * len(batch_keypoints)
        else:
            batch_output_np = to_numpy(batch_outputs, unzip=True)
            batch_keypoints = []
            batch_scores = []
            batch_visibility = []
            for outputs in batch_output_np:
                keypoints, scores = _pack_and_call(outputs, self.decoder.decode)
                batch_keypoints.append(keypoints)
                if isinstance(scores, tuple) and len(scores) == 2:
                    batch_scores.append(scores[0])
                    batch_visibility.append(scores[1])
                else:
                    batch_scores.append(scores)
                    batch_visibility.append(None)
        preds = []
        for keypoints, scores, visibility, slopes in zip(batch_keypoints, batch_scores, batch_visibility, batch_slopes):
            slopes = slopes[None]
            pred = InstanceData(keypoints=keypoints, keypoint_scores=scores, slopes=slopes)
            if visibility is not None:
                pred.keypoints_visible = visibility
            preds.append(pred)
        return preds
OptIntSeq = Optional[Sequence[int]]
@MODELS.register_module()
class SlopeHeatmapHead2(BaseHead):
    """Top-down heatmap head introduced in `Simple Baselines`_ by Xiao et al
    (2018). The head is composed of a few deconvolutional layers followed by a
    convolutional layer to generate heatmaps from low-resolution feature maps.

    Args:
        in_channels (int | Sequence[int]): Number of channels in the input
            feature map
        out_channels (int): Number of channels in the output heatmap
        deconv_out_channels (Sequence[int], optional): The output channel
            number of each deconv layer. Defaults to ``(256, 256, 256)``
        deconv_kernel_sizes (Sequence[int | tuple], optional): The kernel size
            of each deconv layer. Each element should be either an integer for
            both height and width dimensions, or a tuple of two integers for
            the height and the width dimension respectively.Defaults to
            ``(4, 4, 4)``
        conv_out_channels (Sequence[int], optional): The output channel number
            of each intermediate conv layer. ``None`` means no intermediate
            conv layer between deconv layers and the final conv layer.
            Defaults to ``None``
        conv_kernel_sizes (Sequence[int | tuple], optional): The kernel size
            of each intermediate conv layer. Defaults to ``None``
        final_layer (dict): Arguments of the final Conv2d layer.
            Defaults to ``dict(kernel_size=1)``
        loss (Config): Config of the keypoint loss. Defaults to use
            :class:`KeypointMSELoss`
        decoder (Config, optional): The decoder config that controls decoding
            keypoint coordinates from the network output. Defaults to ``None``
        init_cfg (Config, optional): Config to control the initialization. See
            :attr:`default_init_cfg` for default settings
    """
    _version = 2

    def __init__(self, in_channels: Union[int, Sequence[int]], out_channels: int, deconv_out_channels: OptIntSeq=(256, 256, 256), deconv_kernel_sizes: OptIntSeq=(4, 4, 4), conv_out_channels: OptIntSeq=None, conv_kernel_sizes: OptIntSeq=None, conv_strides: OptIntSeq=None, final_layer: dict=None, loss: ConfigType=None, decoder: OptConfigType=None, init_cfg: OptConfigType=None, concat_feats: bool=False):
        if final_layer is None:
            final_layer = dict(kernel_size=1)
        if loss is None:
            loss = dict(type='KeypointMSELoss', use_target_weight=True)
        if init_cfg is None:
            init_cfg = self.default_init_cfg
            self.is_default_cfg = True
        else:
            self.is_default_cfg = False
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.loss_module = MODELS.build(loss)
        self.concat_feats = concat_feats
        if decoder is not None:
            self.decoder = KEYPOINT_CODECS.build(decoder)
        else:
            self.decoder = None
        _setup_heatmap_feature_layers(self, in_channels, out_channels, deconv_out_channels, deconv_kernel_sizes, conv_out_channels, conv_kernel_sizes, final_layer, conv_strides=conv_strides)
        self._register_load_state_dict_pre_hook(self._load_state_dict_pre_hook)

    def init_weights(self):
        if self.is_default_cfg is False:
            ckpt_path = self.init_cfg.get('checkpoint', None)
            if ckpt_path:
                ckpt = torch.load(ckpt_path, map_location='cpu')
                sd = ckpt.get('state_dict', ckpt)
                head_sd = {k.replace('head.', ''): v for k, v in sd.items() if k.startswith('head.')}
                missing, unexpected = self.load_state_dict(head_sd, strict=False)
                logger.info('[Head Init] missing=%s, unexpected=%s', missing, unexpected)
        else:
            super().init_weights()

    def _make_conv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int], layer_strides: Sequence[int]) -> nn.Module:
        """Create convolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size, stride in zip(layer_out_channels, layer_kernel_sizes, layer_strides):
            padding = (kernel_size - 1) // 2
            cfg = dict(type='Conv2d', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
            layers.append(build_conv_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _make_deconv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create deconvolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            if kernel_size == 4:
                padding = 1
                output_padding = 0
            elif kernel_size == 3:
                padding = 1
                output_padding = 1
            elif kernel_size == 2:
                padding = 0
                output_padding = 0
            else:
                raise ValueError(f'Unsupported kernel size {kernel_size} fordeconvlutional layers in {self.__class__.__name__}')
            cfg = dict(type='deconv', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=2, padding=padding, output_padding=output_padding, bias=False)
            layers.append(build_upsample_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    @property
    def default_init_cfg(self):
        init_cfg = [dict(type='Normal', layer=['Conv2d', 'ConvTranspose2d'], std=0.001), dict(type='Constant', layer='BatchNorm2d', val=1)]
        return init_cfg

    def forward(self, feats: Tuple[Tensor]) -> Tensor:
        """Forward the network. The input is multi scale feature maps and the
        output is the heatmap.

        Args:
            feats (Tuple[Tensor]): Multi scale feature maps.

        Returns:
            Tensor: output heatmap.
        """
        if self.concat_feats:
            target_size = feats[0].shape[2:]
            resized = []
            for f in feats:
                if f.shape[2:] != target_size:
                    f = F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
                resized.append(f)
            x = torch.cat(resized, dim=1)
        else:
            x = feats[-1]
        x = self.deconv_layers(x)
        x = self.conv_layers(x)
        x = self.final_layer(x)
        return x

    def predict(self, feats: Features, batch_data_samples: OptSampleList, test_cfg: ConfigType=None) -> Predictions:
        """Predict results from features.

        Args:
            feats (Tuple[Tensor] | List[Tuple[Tensor]]): The multi-stage
                features (or multiple multi-stage features in TTA)
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            test_cfg (dict): The runtime config for testing process. Defaults
                to {}

        Returns:
            Union[InstanceList | Tuple[InstanceList | PixelDataList]]: If
            ``test_cfg['output_heatmap']==True``, return both pose and heatmap
            prediction; otherwise only return the pose prediction.

            The pose prediction is a list of ``InstanceData``, each contains
            the following fields:

                - keypoints (np.ndarray): predicted keypoint coordinates in
                    shape (num_instances, K, D) where K is the keypoint number
                    and D is the keypoint dimension
                - keypoint_scores (np.ndarray): predicted keypoint scores in
                    shape (num_instances, K)

            The heatmap prediction is a list of ``PixelData``, each contains
            the following fields:

                - heatmaps (Tensor): The predicted heatmaps in shape (K, h, w)
        """
        if test_cfg is None:
            test_cfg = {}
        if test_cfg.get('flip_test', False):
            if not (isinstance(feats, list) and len(feats) == 2):
                raise AssertionError('isinstance(feats, list) and len(feats) == 2')
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            _feats, _feats_flip = feats
            _batch_heatmaps = self.forward(_feats)
            _batch_heatmaps_flip = flip_heatmaps(self.forward(_feats_flip), flip_mode=test_cfg.get('flip_mode', 'heatmap'), flip_indices=flip_indices, shift_heatmap=test_cfg.get('shift_heatmap', False))
            batch_heatmaps = (_batch_heatmaps + _batch_heatmaps_flip) * 0.5
        else:
            batch_heatmaps = self.forward(feats)
        preds = self.decode(batch_heatmaps)
        if test_cfg.get('output_heatmaps', False):
            pred_fields = [PixelData(heatmaps=hm) for hm in batch_heatmaps.detach()]
            return (preds, pred_fields)
        else:
            return preds

    def loss(self, feats: Tuple[Tensor], batch_data_samples: OptSampleList, train_cfg: ConfigType=None) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            feats (Tuple[Tensor]): The multi-stage features
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            train_cfg (dict): The runtime config for training process.
                Defaults to {}

        Returns:
            dict: A dictionary of losses.
        """
        pred_fields = self.forward(feats)
        gt_heatmaps = torch.stack([d.gt_fields.heatmaps for d in batch_data_samples])
        keypoint_weights = torch.cat([d.gt_instance_labels.keypoint_weights for d in batch_data_samples])
        losses = dict()
        loss = self.loss_module(pred_fields, gt_heatmaps, keypoint_weights)
        losses.update(loss_kpt=loss)
        if train_cfg is None:
            train_cfg = {}
        if train_cfg.get('compute_acc', True):
            _, avg_acc, _ = pose_pck_accuracy(output=to_numpy(pred_fields), target=to_numpy(gt_heatmaps), mask=to_numpy(keypoint_weights) > 0)
            acc_pose = torch.tensor(avg_acc, device=gt_heatmaps.device)
            losses.update(acc_pose=acc_pose)
        return losses

    def _load_state_dict_pre_hook(self, state_dict, prefix, local_meta, *args, **kwargs):
        """A hook function to convert old-version state dict of
        :class:`TopdownHeatmapSimpleHead` (before MMPose v1.0.0) to a
        compatible format of :class:`HeatmapHead`.

        The hook will be automatically registered during initialization.
        """
        version = local_meta.get('version', None)
        if version and version >= self._version:
            return
        keys = list(state_dict.keys())
        for _k in keys:
            if not _k.startswith(prefix):
                continue
            v = state_dict.pop(_k)
            k = _k[len(prefix):]
            k_parts = k.split('.')
            if k_parts[0] == 'final_layer':
                if len(k_parts) == 3:
                    if not isinstance(self.conv_layers, nn.Sequential):
                        raise AssertionError('isinstance(self.conv_layers, nn.Sequential)')
                    idx = int(k_parts[1])
                    if idx < len(self.conv_layers):
                        k_new = 'conv_layers.' + '.'.join(k_parts[1:])
                    else:
                        k_new = 'final_layer.' + k_parts[2]
                else:
                    k_new = k
            else:
                k_new = k
            state_dict[prefix + k_new] = v

    def decode(self, batch_outputs: Union[Tensor, Tuple[Tensor]]) -> InstanceList:
        """Decode keypoints from outputs.

        Args:
            batch_outputs (Tensor | Tuple[Tensor]): The network outputs of
                a data batch

        Returns:
            List[InstanceData]: A list of InstanceData, each contains the
            decoded pose information of the instances of one data sample.
        """

        def _pack_and_call(args, func):
            if not isinstance(args, tuple):
                args = (args,)
            return func(*args)
        if self.decoder is None:
            raise RuntimeError(f'The decoder has not been set in {self.__class__.__name__}. Please set the decoder configs in the init parameters to enable head methods `head.predict()` and `head.decode()`')
        if self.decoder.support_batch_decoding:
            batch_slopes = []
            batch_keypoints, batch_scores = _pack_and_call(batch_outputs, self.decoder.batch_decode)
            if isinstance(batch_scores, tuple) and len(batch_scores) == 2:
                batch_scores, batch_visibility = batch_scores
            else:
                batch_visibility = [None] * len(batch_keypoints)
        else:
            batch_output_np = to_numpy(batch_outputs, unzip=True)
            batch_keypoints = []
            batch_scores = []
            batch_visibility = []
            batch_slopes = []
            for outputs in batch_output_np:
                keypoints, scores, slopes = _pack_and_call(outputs, self.decoder.decode)
                batch_keypoints.append(keypoints)
                batch_slopes.append(slopes)
                if isinstance(scores, tuple) and len(scores) == 2:
                    batch_scores.append(scores[0])
                    batch_visibility.append(scores[1])
                else:
                    batch_scores.append(scores)
                    batch_visibility.append(None)
        preds = []
        for keypoints, scores, visibility, slopes in zip(batch_keypoints, batch_scores, batch_visibility, batch_slopes):
            slopes = slopes.reshape(1, 4, 2)
            pred = InstanceData(keypoints=keypoints, keypoint_scores=scores, slopes=slopes)
            if visibility is not None:
                pred.keypoints_visible = visibility
            preds.append(pred)
        return preds
@MODELS.register_module()
class SlopeHeatmapHeadLargeHeatmaps(BaseHead):
    """Top-down heatmap head introduced in `Simple Baselines`_ by Xiao et al
    (2018). The head is composed of a few deconvolutional layers followed by a
    convolutional layer to generate heatmaps from low-resolution feature maps.

    Args:
        in_channels (int | Sequence[int]): Number of channels in the input
            feature map
        out_channels (int): Number of channels in the output heatmap
        deconv_out_channels (Sequence[int], optional): The output channel
            number of each deconv layer. Defaults to ``(256, 256, 256)``
        deconv_kernel_sizes (Sequence[int | tuple], optional): The kernel size
            of each deconv layer. Each element should be either an integer for
            both height and width dimensions, or a tuple of two integers for
            the height and the width dimension respectively.Defaults to
            ``(4, 4, 4)``
        conv_out_channels (Sequence[int], optional): The output channel number
            of each intermediate conv layer. ``None`` means no intermediate
            conv layer between deconv layers and the final conv layer.
            Defaults to ``None``
        conv_kernel_sizes (Sequence[int | tuple], optional): The kernel size
            of each intermediate conv layer. Defaults to ``None``
        final_layer (dict): Arguments of the final Conv2d layer.
            Defaults to ``dict(kernel_size=1)``
        loss (Config): Config of the keypoint loss. Defaults to use
            :class:`KeypointMSELoss`
        decoder (Config, optional): The decoder config that controls decoding
            keypoint coordinates from the network output. Defaults to ``None``
        init_cfg (Config, optional): Config to control the initialization. See
            :attr:`default_init_cfg` for default settings

    .. _`Simple Baselines`: https://arxiv.org/abs/1804.06208
    """
    _version = 2

    def __init__(self, in_channels: Union[int, Sequence[int]], out_channels: int, deconv_out_channels: OptIntSeq=(256, 256, 256), deconv_kernel_sizes: OptIntSeq=(4, 4, 4), conv_out_channels: OptIntSeq=None, conv_kernel_sizes: OptIntSeq=None, final_layer: dict=None, loss: ConfigType=None, decoder: OptConfigType=None, init_cfg: OptConfigType=None):
        if final_layer is None:
            final_layer = dict(kernel_size=1)
        if loss is None:
            loss = dict(type='KeypointMSELoss', use_target_weight=True)
        if init_cfg is None:
            init_cfg = self.default_init_cfg
        super().__init__(init_cfg)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.loss_module = MODELS.build(loss)
        if decoder is not None:
            self.decoder = KEYPOINT_CODECS.build(decoder)
        else:
            self.decoder = None
        _setup_heatmap_feature_layers(self, in_channels, out_channels, deconv_out_channels, deconv_kernel_sizes, conv_out_channels, conv_kernel_sizes, final_layer)
        self._register_load_state_dict_pre_hook(self._load_state_dict_pre_hook)

    def _make_conv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create convolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            padding = (kernel_size - 1) // 2
            cfg = dict(type='Conv2d', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=padding)
            layers.append(build_conv_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _make_deconv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create deconvolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            if kernel_size == 4:
                padding = 1
                output_padding = 0
            elif kernel_size == 3:
                padding = 1
                output_padding = 1
            elif kernel_size == 2:
                padding = 0
                output_padding = 0
            else:
                raise ValueError(f'Unsupported kernel size {kernel_size} fordeconvlutional layers in {self.__class__.__name__}')
            cfg = dict(type='deconv', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=2, padding=padding, output_padding=output_padding, bias=False)
            layers.append(build_upsample_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    @property
    def default_init_cfg(self):
        init_cfg = [dict(type='Normal', layer=['Conv2d', 'ConvTranspose2d'], std=0.001), dict(type='Constant', layer='BatchNorm2d', val=1)]
        return init_cfg

    def forward(self, feats: Tuple[Tensor]) -> Tensor:
        """Forward the network. The input is multi scale feature maps and the
        output is the heatmap.

        Args:
            feats (Tuple[Tensor]): Multi scale feature maps.

        Returns:
            Tensor: output heatmap.
        """
        x = feats[-1]
        x = self.deconv_layers(x)
        x = self.conv_layers(x)
        x = self.final_layer(x)
        return x

    def predict(self, feats: Features, batch_data_samples: OptSampleList, test_cfg: ConfigType=None) -> Predictions:
        """Predict results from features.

        Args:
            feats (Tuple[Tensor] | List[Tuple[Tensor]]): The multi-stage
                features (or multiple multi-stage features in TTA)
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            test_cfg (dict): The runtime config for testing process. Defaults
                to {}

        Returns:
            Union[InstanceList | Tuple[InstanceList | PixelDataList]]: If
            ``test_cfg['output_heatmap']==True``, return both pose and heatmap
            prediction; otherwise only return the pose prediction.

            The pose prediction is a list of ``InstanceData``, each contains
            the following fields:

                - keypoints (np.ndarray): predicted keypoint coordinates in
                    shape (num_instances, K, D) where K is the keypoint number
                    and D is the keypoint dimension
                - keypoint_scores (np.ndarray): predicted keypoint scores in
                    shape (num_instances, K)

            The heatmap prediction is a list of ``PixelData``, each contains
            the following fields:

                - heatmaps (Tensor): The predicted heatmaps in shape (K, h, w)
        """
        if test_cfg is None:
            test_cfg = {}
        if test_cfg.get('flip_test', False):
            if not (isinstance(feats, list) and len(feats) == 2):
                raise AssertionError('isinstance(feats, list) and len(feats) == 2')
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            _feats, _feats_flip = feats
            _batch_heatmaps = self.forward(_feats)
            _batch_heatmaps_flip = flip_heatmaps(self.forward(_feats_flip), flip_mode=test_cfg.get('flip_mode', 'heatmap'), flip_indices=flip_indices, shift_heatmap=test_cfg.get('shift_heatmap', False))
            batch_heatmaps = (_batch_heatmaps + _batch_heatmaps_flip) * 0.5
        else:
            batch_heatmaps = self.forward(feats)
        preds = self.decode(batch_heatmaps)
        if test_cfg.get('output_heatmaps', False):
            pred_fields = [PixelData(heatmaps=hm) for hm in batch_heatmaps.detach()]
            return (preds, pred_fields)
        else:
            return preds

    def loss(self, feats: Tuple[Tensor], batch_data_samples: OptSampleList, train_cfg: ConfigType=None) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            feats (Tuple[Tensor]): The multi-stage features
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            train_cfg (dict): The runtime config for training process.
                Defaults to {}

        Returns:
            dict: A dictionary of losses.
        """
        pred_fields = self.forward(feats)
        gt_heatmaps = torch.stack([d.gt_fields.heatmaps for d in batch_data_samples])
        keypoint_weights = torch.cat([d.gt_instance_labels.keypoint_weights for d in batch_data_samples])
        losses = dict()
        loss = self.loss_module(pred_fields, gt_heatmaps, keypoint_weights)
        losses.update(loss_kpt=loss)
        if train_cfg is None:
            train_cfg = {}
        if train_cfg.get('compute_acc', True):
            _, avg_acc, _ = pose_pck_accuracy(output=to_numpy(pred_fields), target=to_numpy(gt_heatmaps), mask=to_numpy(keypoint_weights) > 0)
            acc_pose = torch.tensor(avg_acc, device=gt_heatmaps.device)
            losses.update(acc_pose=acc_pose)
        return losses

    def _load_state_dict_pre_hook(self, state_dict, prefix, local_meta, *args, **kwargs):
        """A hook function to convert old-version state dict of
        :class:`TopdownHeatmapSimpleHead` (before MMPose v1.0.0) to a
        compatible format of :class:`HeatmapHead`.

        The hook will be automatically registered during initialization.
        """
        version = local_meta.get('version', None)
        if version and version >= self._version:
            return
        keys = list(state_dict.keys())
        for _k in keys:
            if not _k.startswith(prefix):
                continue
            v = state_dict.pop(_k)
            k = _k[len(prefix):]
            k_parts = k.split('.')
            if k_parts[0] == 'final_layer':
                if len(k_parts) == 3:
                    if not isinstance(self.conv_layers, nn.Sequential):
                        raise AssertionError('isinstance(self.conv_layers, nn.Sequential)')
                    idx = int(k_parts[1])
                    if idx < len(self.conv_layers):
                        k_new = 'conv_layers.' + '.'.join(k_parts[1:])
                    else:
                        k_new = 'final_layer.' + k_parts[2]
                else:
                    k_new = k
            else:
                k_new = k
            state_dict[prefix + k_new] = v

    def decode(self, batch_outputs: Union[Tensor, Tuple[Tensor]]) -> InstanceList:
        """Decode keypoints from outputs.

        Args:
            batch_outputs (Tensor | Tuple[Tensor]): The network outputs of
                a data batch

        Returns:
            List[InstanceData]: A list of InstanceData, each contains the
            decoded pose information of the instances of one data sample.
        """

        def _pack_and_call(args, func):
            if not isinstance(args, tuple):
                args = (args,)
            return func(*args)
        if self.decoder is None:
            raise RuntimeError(f'The decoder has not been set in {self.__class__.__name__}. Please set the decoder configs in the init parameters to enable head methods `head.predict()` and `head.decode()`')
        if self.decoder.support_batch_decoding:
            batch_slopes = []
            batch_keypoints, batch_scores = _pack_and_call(batch_outputs, self.decoder.batch_decode)
            if isinstance(batch_scores, tuple) and len(batch_scores) == 2:
                batch_scores, batch_visibility = batch_scores
            else:
                batch_visibility = [None] * len(batch_keypoints)
        else:
            batch_output_np = to_numpy(batch_outputs, unzip=True)
            batch_keypoints = []
            batch_scores = []
            batch_visibility = []
            batch_slopes = []
            for outputs in batch_output_np:
                keypoints, scores, slopes = _pack_and_call(outputs, self.decoder.decode)
                batch_keypoints.append(keypoints)
                batch_slopes.append(slopes)
                if isinstance(scores, tuple) and len(scores) == 2:
                    batch_scores.append(scores[0])
                    batch_visibility.append(scores[1])
                else:
                    batch_scores.append(scores)
                    batch_visibility.append(None)
        preds = []
        for keypoints, scores, visibility, slopes in zip(batch_keypoints, batch_scores, batch_visibility, batch_slopes):
            slopes = slopes.reshape(1, 4, 2)
            pred = InstanceData(keypoints=keypoints, keypoint_scores=scores, slopes=slopes)
            if visibility is not None:
                pred.keypoints_visible = visibility
            preds.append(pred)
        return preds
@MODELS.register_module()
class HeatmapHeadLrySlope(BaseHead):
    """Top-down heatmap head introduced in `Simple Baselines`_ by Xiao et al
    (2018). The head is composed of a few deconvolutional layers followed by a
    convolutional layer to generate heatmaps from low-resolution feature maps.

    Args:
        in_channels (int | Sequence[int]): Number of channels in the input
            feature map
        out_channels (int): Number of channels in the output heatmap
        deconv_out_channels (Sequence[int], optional): The output channel
            number of each deconv layer. Defaults to ``(256, 256, 256)``
        deconv_kernel_sizes (Sequence[int | tuple], optional): The kernel size
            of each deconv layer. Each element should be either an integer for
            both height and width dimensions, or a tuple of two integers for
            the height and the width dimension respectively.Defaults to
            ``(4, 4, 4)``
        conv_out_channels (Sequence[int], optional): The output channel number
            of each intermediate conv layer. ``None`` means no intermediate
            conv layer between deconv layers and the final conv layer.
            Defaults to ``None``
        conv_kernel_sizes (Sequence[int | tuple], optional): The kernel size
            of each intermediate conv layer. Defaults to ``None``
        final_layer (dict): Arguments of the final Conv2d layer.
            Defaults to ``dict(kernel_size=1)``
        loss (Config): Config of the keypoint loss. Defaults to use
            :class:`KeypointMSELoss`
        decoder (Config, optional): The decoder config that controls decoding
            keypoint coordinates from the network output. Defaults to ``None``
        init_cfg (Config, optional): Config to control the initialization. See
            :attr:`default_init_cfg` for default settings

    .. _`Simple Baselines`: https://arxiv.org/abs/1804.06208
    """
    _version = 2

    def __init__(self, in_channels: Union[int, Sequence[int]], out_channels: int, deconv_out_channels: OptIntSeq=(256, 256, 256), deconv_kernel_sizes: OptIntSeq=(4, 4, 4), conv_out_channels: OptIntSeq=None, conv_kernel_sizes: OptIntSeq=None, final_layer=None, loss=None, decoder: OptConfigType=None, init_cfg: OptConfigType=None):
        if loss is None:
            loss = dict(type='KeypointMSELoss', use_target_weight=True)
        if final_layer is None:
            final_layer = dict(kernel_size=1)
        if init_cfg is None:
            init_cfg = self.default_init_cfg
        super().__init__(init_cfg)
        self.l1_loss = nn.L1Loss()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.loss_module = MODELS.build(loss)
        if decoder is not None:
            self.decoder = KEYPOINT_CODECS.build(decoder)
        else:
            self.decoder = None
        _setup_heatmap_feature_layers(self, in_channels, out_channels, deconv_out_channels, deconv_kernel_sizes, conv_out_channels, conv_kernel_sizes, final_layer)
        self._register_load_state_dict_pre_hook(self._load_state_dict_pre_hook)

    def _make_regression_layer(self, input_size, layer_sizes):
        layers = []
        last_size = input_size
        for hidden_size in layer_sizes[:-1]:
            layers.append(nn.Linear(last_size, hidden_size))
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.ReLU(inplace=True))
            last_size = hidden_size
        layers.append(nn.Linear(last_size, layer_sizes[-1]))
        return nn.Sequential(*layers)

    def _make_conv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create convolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            padding = (kernel_size - 1) // 2
            cfg = dict(type='Conv2d', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=1, padding=padding)
            layers.append(build_conv_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    def _make_deconv_layers(self, in_channels: int, layer_out_channels: Sequence[int], layer_kernel_sizes: Sequence[int]) -> nn.Module:
        """Create deconvolutional layers by given parameters."""
        layers = []
        for out_channels, kernel_size in zip(layer_out_channels, layer_kernel_sizes):
            if kernel_size == 4:
                padding = 1
                output_padding = 0
            elif kernel_size == 3:
                padding = 1
                output_padding = 1
            elif kernel_size == 2:
                padding = 0
                output_padding = 0
            else:
                raise ValueError(f'Unsupported kernel size {kernel_size} fordeconvlutional layers in {self.__class__.__name__}')
            cfg = dict(type='deconv', in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=2, padding=padding, output_padding=output_padding, bias=False)
            layers.append(build_upsample_layer(cfg))
            layers.append(nn.BatchNorm2d(num_features=out_channels))
            layers.append(nn.ReLU(inplace=True))
            in_channels = out_channels
        return nn.Sequential(*layers)

    @property
    def default_init_cfg(self):
        init_cfg = [dict(type='Normal', layer=['Conv2d', 'ConvTranspose2d'], std=0.001), dict(type='Constant', layer='BatchNorm2d', val=1)]
        return init_cfg

    def forward(self, feats: Tuple[Tensor]) -> Tensor:
        """Forward the network. The input is multi scale feature maps and the
        output is the heatmap.

        Args:
            feats (Tuple[Tensor]): Multi scale feature maps.

        Returns:
            Tensor: output heatmap.
        """
        x = feats[-1]
        x = self.deconv_layers(x)
        inner_layer = self.conv_layers(x)
        x = self.final_layer(inner_layer)
        return x

    def predict(self, feats: Features, batch_data_samples: OptSampleList, test_cfg: ConfigType=None) -> Predictions:
        """Predict results from features.

        Args:
            feats (Tuple[Tensor] | List[Tuple[Tensor]]): The multi-stage
                features (or multiple multi-stage features in TTA)
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            test_cfg (dict): The runtime config for testing process. Defaults
                to {}

        Returns:
            Union[InstanceList | Tuple[InstanceList | PixelDataList]]: If
            ``test_cfg['output_heatmap']==True``, return both pose and heatmap
            prediction; otherwise only return the pose prediction.

            The pose prediction is a list of ``InstanceData``, each contains
            the following fields:

                - keypoints (np.ndarray): predicted keypoint coordinates in
                    shape (num_instances, K, D) where K is the keypoint number
                    and D is the keypoint dimension
                - keypoint_scores (np.ndarray): predicted keypoint scores in
                    shape (num_instances, K)

            The heatmap prediction is a list of ``PixelData``, each contains
            the following fields:

                - heatmaps (Tensor): The predicted heatmaps in shape (K, h, w)
        """
        if test_cfg is None:
            test_cfg = {}
        if test_cfg.get('flip_test', False):
            if not (isinstance(feats, list) and len(feats) == 2):
                raise AssertionError('isinstance(feats, list) and len(feats) == 2')
            flip_indices = batch_data_samples[0].metainfo['flip_indices']
            _feats, _feats_flip = feats
            _batch_heatmaps = self.forward(_feats)
            _batch_heatmaps_flip = flip_heatmaps(self.forward(_feats_flip), flip_mode=test_cfg.get('flip_mode', 'heatmap'), flip_indices=flip_indices, shift_heatmap=test_cfg.get('shift_heatmap', False))
            batch_heatmaps = (_batch_heatmaps + _batch_heatmaps_flip) * 0.5
        else:
            batch_heatmaps = self.forward(feats)
        preds = self.decode(batch_heatmaps)
        if test_cfg.get('output_heatmaps', False):
            pred_fields = [PixelData(heatmaps=hm) for hm in batch_heatmaps.detach()]
            return (preds, pred_fields)
        else:
            return preds

    def loss(self, feats: Tuple[Tensor], batch_data_samples: OptSampleList, train_cfg: ConfigType=None) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            feats (Tuple[Tensor]): The multi-stage features
            batch_data_samples (List[:obj:`PoseDataSample`]): The batch
                data samples
            train_cfg (dict): The runtime config for training process.
                Defaults to {}

        Returns:
            dict: A dictionary of losses.
        """
        pred_fields = self.forward(feats)
        gt_heatmaps = torch.stack([d.gt_fields.heatmaps for d in batch_data_samples])
        gt_angle = torch.stack([d.gt_angle for d in batch_data_samples]).squeeze(1)
        gt_midpoint = torch.stack([d.gt_midpoint for d in batch_data_samples]).squeeze(1)
        keypoint_weights = torch.cat([d.gt_instance_labels.keypoint_weights for d in batch_data_samples])
        losses = dict()
        loss_keypoint = self.loss_module(pred_fields, gt_heatmaps, keypoint_weights)
        loss = loss_keypoint
        losses.update(loss_kpt=loss)
        if train_cfg is None:
            train_cfg = {}
        if train_cfg.get('compute_acc', True):
            _, avg_acc, _ = pose_pck_accuracy(output=to_numpy(pred_fields), target=to_numpy(gt_heatmaps), mask=to_numpy(keypoint_weights) > 0)
            acc_pose = torch.tensor(avg_acc, device=gt_heatmaps.device)
            losses.update(acc_pose=acc_pose)
        return losses

    def _load_state_dict_pre_hook(self, state_dict, prefix, local_meta, *args, **kwargs):
        """A hook function to convert old-version state dict of
        :class:`TopdownHeatmapSimpleHead` (before MMPose v1.0.0) to a
        compatible format of :class:`HeatmapHead`.

        The hook will be automatically registered during initialization.
        """
        version = local_meta.get('version', None)
        if version and version >= self._version:
            return
        keys = list(state_dict.keys())
        for _k in keys:
            if not _k.startswith(prefix):
                continue
            v = state_dict.pop(_k)
            k = _k[len(prefix):]
            k_parts = k.split('.')
            if k_parts[0] == 'final_layer':
                if len(k_parts) == 3:
                    if not isinstance(self.conv_layers, nn.Sequential):
                        raise AssertionError('isinstance(self.conv_layers, nn.Sequential)')
                    idx = int(k_parts[1])
                    if idx < len(self.conv_layers):
                        k_new = 'conv_layers.' + '.'.join(k_parts[1:])
                    else:
                        k_new = 'final_layer.' + k_parts[2]
                else:
                    k_new = k
            else:
                k_new = k
            state_dict[prefix + k_new] = v

    def decode(self, batch_outputs: Union[Tensor, Tuple[Tensor]]) -> InstanceList:
        """Decode keypoints from outputs.

        Args:
            batch_outputs (Tensor | Tuple[Tensor]): The network outputs of
                a data batch

        Returns:
            List[InstanceData]: A list of InstanceData, each contains the
            decoded pose information of the instances of one data sample.
        """

        def _pack_and_call(args, func):
            if not isinstance(args, tuple):
                args = (args,)
            return func(*args)
        if self.decoder is None:
            raise RuntimeError(f'The decoder has not been set in {self.__class__.__name__}. Please set the decoder configs in the init parameters to enable head methods `head.predict()` and `head.decode()`')
        if self.decoder.support_batch_decoding:
            batch_slopes = []
            batch_keypoints, batch_scores = _pack_and_call(batch_outputs, self.decoder.batch_decode)
            if isinstance(batch_scores, tuple) and len(batch_scores) == 2:
                batch_scores, batch_visibility = batch_scores
            else:
                batch_visibility = [None] * len(batch_keypoints)
        else:
            batch_output_np = to_numpy(batch_outputs, unzip=True)
            batch_keypoints = []
            batch_scores = []
            batch_visibility = []
            batch_slopes = []
            for outputs in batch_output_np:
                keypoints, scores, slopes = _pack_and_call(outputs, self.decoder.decode)
                batch_keypoints.append(keypoints)
                batch_slopes.append(slopes)
                if isinstance(scores, tuple) and len(scores) == 2:
                    batch_scores.append(scores[0])
                    batch_visibility.append(scores[1])
                else:
                    batch_scores.append(scores)
                    batch_visibility.append(None)
        preds = []
        for keypoints, scores, visibility, slopes in zip(batch_keypoints, batch_scores, batch_visibility, batch_slopes):
            slopes = slopes.reshape(1, 4)
            pred = InstanceData(keypoints=keypoints, keypoint_scores=scores, slopes=slopes)
            if visibility is not None:
                pred.keypoints_visible = visibility
            preds.append(pred)
        return preds
