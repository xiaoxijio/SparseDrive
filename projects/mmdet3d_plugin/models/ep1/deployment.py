"""S7 single-ONNX export adapter. No changes to the training model or weights."""
import copy
from types import MethodType
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ..blocks import DeformableFeatureAggregation
from ..detection3d.detection3d_head import Sparse4DHead

INPUT_NAMES = ['img', 'history_feature', 'history_anchor', 'history_confidence',
               'history_transform', 'time_interval', 'history_valid']
OUTPUT_NAMES = ['det_logits', 'det_boxes', 'det_quality', 'occ_logits',
                'next_history_feature', 'next_history_anchor', 'next_history_confidence']


def history_is_valid(dt, previous_scene, current_scene):
    """Host-side validity; call before feeding the numeric 0/1 flag to ONNX."""
    return (previous_scene is not None and current_scene is not None
            and previous_scene == current_scene and np.isfinite(dt) and 0 < dt <= 2.)


def deployment_bank_get(self, batch_size, metas=None, dn_metas=None):
    feature = self.instance_feature[None].expand(batch_size, -1, -1)
    anchor = self.anchor[None].expand(batch_size, -1, -1)
    self.mask = metas['history_valid'] > .5
    valid = self.mask[:, None, None]
    self.cached_feature = torch.where(valid, metas['history_feature'], torch.zeros_like(metas['history_feature']))
    history_anchor = torch.where(valid, metas['history_anchor'], torch.zeros_like(metas['history_anchor']))
    dt = metas['time_interval']
    safe_dt = torch.where(self.mask, dt, torch.zeros_like(dt))
    projected = self.anchor_handler.anchor_projection(
        history_anchor, [metas['history_transform']], time_intervals=[-safe_dt])[0]
    self.cached_anchor = torch.where(valid, projected, torch.zeros_like(projected))
    self.confidence = torch.where(self.mask[:, None], metas['history_confidence'],
                                  torch.zeros_like(metas['history_confidence']))
    interval = torch.where(self.mask, dt, torch.full_like(dt, self.default_time_interval))
    return feature, anchor, self.cached_feature, self.cached_anchor, interval


def single_temporal_attention(self, index, query, key=None, value=None,
                              query_pos=None, key_pos=None, **kwargs):
    if self.operation_order[index] != 'temp_gnn':
        return Sparse4DHead.graph_model(self, index, query, key, value,
                                        query_pos=query_pos, key_pos=key_pos, **kwargs)
    # Preserve the original no-history semantics: V is concatenated current
    # query+position, whereas history V goes through fc_before.
    attention = self.layers[index]
    mha = attention.attn
    q = torch.cat([query, query_pos], -1)
    hk = torch.cat([key, key_pos], -1)
    hv = self.fc_before(value)
    pad = q.shape[1] - hk.shape[1]
    hk, hv = F.pad(hk, (0, 0, 0, pad)), F.pad(hv, (0, 0, 0, pad))
    # Arithmetic selection avoids the NPU Select path. The mask is 0/1, so
    # this is exactly the same choice as torch.where for finite tensors.
    valid = self.instance_bank.mask.to(hk.dtype)[:, None, None]
    k, v = hk * valid + q * (1 - valid), hv * valid + q * (1 - valid)
    weights = mha.in_proj_weight.chunk(3)
    biases = (None, None, None) if mha.in_proj_bias is None else mha.in_proj_bias.chunk(3)
    q, k, v = [F.linear(x, w, bias) for x, w, bias in zip((q, k, v), weights, biases)]
    b, nq, channels = q.shape
    heads, dim = mha.num_heads, mha.head_dim
    q, k, v = [x.reshape(b, nq, heads, dim).transpose(1, 2) for x in (q, k, v)]
    scores = (q * (dim ** -.5)) @ k.transpose(-2, -1)
    # Only the first T history keys are valid. First frames use all Q current keys.
    keep = torch.cat([query.new_ones(b, key.shape[1]),
                      (1. - self.instance_bank.mask.to(query.dtype))[:, None].expand(b, pad)], 1)
    # Quantization-friendly equivalent of masking invalid keys with -1e4 before
    # softmax: softmax first, zero invalid weights, then renormalize over valid
    # keys.  Exactly softmax over the valid subset, without a 1e4 outlier that
    # destroys S8 score quantization.
    keep = keep[:, None, None, :]
    weights = scores.softmax(-1) * keep
    weights = weights / weights.sum(-1, keepdim=True)
    context = (weights @ v).transpose(1, 2).reshape(b, nq, channels)
    result = torch.cat([query, query_pos], -1) + mha.out_proj(context)
    return self.fc_after(result)


def numeric_boundary_sampling(feature_maps, key_points, projection_mat, image_wh=None,
                               strict_image_bounds=False):
    # Keep the original bilinear operation; replace unsupported logical mask ops.
    points = DeformableFeatureAggregation.project_points(key_points, projection_mat, image_wh)
    valid_xy = (points > 0).to(points.dtype) * (points < 1).to(points.dtype)
    valid = valid_xy[..., 0] * valid_xy[..., 1]
    grid = (points * 2 - 1).flatten(end_dim=1)
    grid = torch.clamp(grid, -2.0, 2.0)  # avoid FP16 overflow for out-of-image points
    features = torch.stack([F.grid_sample(f.flatten(end_dim=1), grid,
                                        mode='bilinear', padding_mode='zeros', align_corners=False)
                            for f in feature_maps], dim=1)
    b, cams = feature_maps[0].shape[:2]
    features = features.reshape(b, cams, len(feature_maps), feature_maps[0].shape[2],
                                key_points.shape[1], key_points.shape[2]).permute(0, 4, 1, 2, 5, 3)
    if strict_image_bounds:
        features = features * valid.permute(0, 2, 1, 3)[:, :, :, None, :, None]
    return features


def rank_six_fusion(self, features, weights):
    b, q, cams, levels, points, groups = weights.shape
    grouped = features.reshape(b * q, cams, levels, points, groups, self.group_dims)
    weighted = grouped * weights.reshape(b * q, cams, levels, points, groups, 1)
    return weighted.sum(1).sum(1).reshape(b, q, points, self.embed_dims)


class CachedInitialEncoder(nn.Module):
    """First encoder call receives the checkpoint's fixed initial anchors."""
    def __init__(self, original, initial_anchor):
        super().__init__()
        self.original = original
        with torch.no_grad():
            self.register_buffer('initial_embedding', original(initial_anchor).detach())
        self.first = True

    def forward(self, anchor):
        if self.first:
            self.first = False
            return self.initial_embedding
        return self.original(anchor)


class RuntimeDetectionDeployment(nn.Module):
    """Common runtime projection and history adapter."""
    def __init__(self, model, image_wh):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        self.register_buffer('image_wh', image_wh.detach().clone())
        head = self.model.head.det_head
        head.anchor_encoder = CachedInitialEncoder(head.anchor_encoder, head.instance_bank.anchor[None])
        head.graph_model = MethodType(single_temporal_attention, head)
        head.instance_bank.get = MethodType(deployment_bank_get, head.instance_bank)
        for module in self.model.modules():
            if isinstance(module, DeformableFeatureAggregation):
                module.feature_sampling = numeric_boundary_sampling
                module.multi_view_level_fusion = MethodType(rank_six_fusion, module)
