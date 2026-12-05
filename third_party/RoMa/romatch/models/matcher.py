import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import warnings
from warnings import warn
from PIL import Image

from ..utils import get_tuple_transform_ops
from ..utils.local_correlation import local_correlation
from ..utils.utils import check_rgb, cls_to_flow_refine, get_autocast_params, check_not_i16
from ..utils.kde import kde
import time

class ConvRefiner(nn.Module):
    def __init__(
        self,
        in_dim=6,
        hidden_dim=16,
        out_dim=2,
        dw=False,
        kernel_size=5,
        hidden_blocks=3,
        displacement_emb = None,
        displacement_emb_dim = None,
        local_corr_radius = None,
        corr_in_other = None,
        no_im_B_fm = False,
        amp = False,
        concat_logits = False,
        use_bias_block_1 = True,
        use_cosine_corr = False,
        disable_local_corr_grad = False,
        is_classifier = False,
        sample_mode = "bilinear",
        norm_type = nn.BatchNorm2d,
        bn_momentum = 0.1,
        amp_dtype = torch.float16,
    ):
        super().__init__()
        self.bn_momentum = bn_momentum
        self.block1 = self.create_block(
            in_dim, hidden_dim, dw=dw, kernel_size=kernel_size, bias = use_bias_block_1,
        )
        self.hidden_blocks = nn.Sequential(
            *[
                self.create_block(
                    hidden_dim,
                    hidden_dim,
                    dw=dw,
                    kernel_size=kernel_size,
                    norm_type=norm_type,
                )
                for hb in range(hidden_blocks)
            ]
        )
        self.hidden_blocks = self.hidden_blocks
        self.out_conv = nn.Conv2d(hidden_dim, out_dim, 1, 1, 0)
        if displacement_emb:
            self.has_displacement_emb = True
            self.disp_emb = nn.Conv2d(2,displacement_emb_dim,1,1,0)
        else:
            self.has_displacement_emb = False
        self.local_corr_radius = local_corr_radius
        self.corr_in_other = corr_in_other
        self.no_im_B_fm = no_im_B_fm
        self.amp = amp
        self.concat_logits = concat_logits
        self.use_cosine_corr = use_cosine_corr
        self.disable_local_corr_grad = disable_local_corr_grad
        self.is_classifier = is_classifier
        self.sample_mode = sample_mode
        self.amp_dtype = amp_dtype
        
    def create_block(
        self,
        in_dim,
        out_dim,
        dw=False,
        kernel_size=5,
        bias = True,
        norm_type = nn.BatchNorm2d,
    ):
        num_groups = 1 if not dw else in_dim
        if dw:
            assert (
                out_dim % in_dim == 0
            ), "outdim must be divisible by indim for depthwise"
        conv1 = nn.Conv2d(
            in_dim,
            out_dim,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=num_groups,
            bias=bias,
        )
        norm = norm_type(out_dim, momentum = self.bn_momentum) if norm_type is nn.BatchNorm2d else norm_type(num_channels = out_dim)
        relu = nn.ReLU(inplace=True)
        conv2 = nn.Conv2d(out_dim, out_dim, 1, 1, 0)
        return nn.Sequential(conv1, norm, relu, conv2)
        
    def forward(self, x, y, flow, scale_factor = 1, logits = None):
        b,c,hs,ws = x.shape
        autocast_device, autocast_enabled, autocast_dtype = get_autocast_params(x.device, enabled=self.amp, dtype=self.amp_dtype)
        with torch.autocast(autocast_device, enabled=autocast_enabled, dtype = autocast_dtype):            
            x_hat = F.grid_sample(y, flow.permute(0, 2, 3, 1), align_corners=False, mode = self.sample_mode)
            if self.has_displacement_emb:
                im_A_coords = torch.meshgrid(
                (
                    torch.linspace(-1 + 1 / hs, 1 - 1 / hs, hs, device=x.device),
                    torch.linspace(-1 + 1 / ws, 1 - 1 / ws, ws, device=x.device),
                ), indexing='ij'
                )
                im_A_coords = torch.stack((im_A_coords[1], im_A_coords[0]))
                im_A_coords = im_A_coords[None].expand(b, 2, hs, ws)
                in_displacement = flow-im_A_coords
                emb_in_displacement = self.disp_emb(40/32 * scale_factor * in_displacement)
                if self.local_corr_radius:
                    if self.corr_in_other:
                        # Corr in other means take a kxk grid around the predicted coordinate in other image
                        local_corr = local_correlation(x,y,local_radius=self.local_corr_radius,flow = flow, 
                                                       sample_mode = self.sample_mode)
                    else:
                        raise NotImplementedError("Local corr in own frame should not be used.")
                    if self.no_im_B_fm:
                        x_hat = torch.zeros_like(x)
                    d = torch.cat((x, x_hat, emb_in_displacement, local_corr), dim=1)
                else:    
                    d = torch.cat((x, x_hat, emb_in_displacement), dim=1)
            else:
                if self.no_im_B_fm:
                    x_hat = torch.zeros_like(x)
                d = torch.cat((x, x_hat), dim=1)
            if self.concat_logits:
                d = torch.cat((d, logits), dim=1)
            d = self.block1(d)
            d = self.hidden_blocks(d)
        d = self.out_conv(d.float())
        displacement, certainty = d[:, :-1], d[:, -1:]
        return displacement, certainty

class CosKernel(nn.Module):  # similar to softmax kernel
    def __init__(self, T, learn_temperature=False):
        super().__init__()
        self.learn_temperature = learn_temperature
        if self.learn_temperature:
            self.T = nn.Parameter(torch.tensor(T))
        else:
            self.T = T

    def __call__(self, x, y, eps=1e-6):
        c = torch.einsum("bnd,bmd->bnm", x, y) / (
            x.norm(dim=-1)[..., None] * y.norm(dim=-1)[:, None] + eps
        )
        if self.learn_temperature:
            T = self.T.abs() + 0.01
        else:
            T = torch.tensor(self.T, device=c.device)
        K = ((c - 1.0) / T).exp()
        return K

class GP(nn.Module):
    def __init__(
        self,
        kernel,
        T=1,
        learn_temperature=False,
        only_attention=False,
        gp_dim=64,
        basis="fourier",
        covar_size=5,
        only_nearest_neighbour=False,
        sigma_noise=0.1,
        no_cov=False,
        predict_features = False,
    ):
        super().__init__()
        self.K = kernel(T=T, learn_temperature=learn_temperature)
        self.sigma_noise = sigma_noise
        self.covar_size = covar_size
        self.pos_conv = torch.nn.Conv2d(2, gp_dim, 1, 1)
        self.only_attention = only_attention
        self.only_nearest_neighbour = only_nearest_neighbour
        self.basis = basis
        self.no_cov = no_cov
        self.dim = gp_dim
        self.predict_features = predict_features

    def get_local_cov(self, cov):
        K = self.covar_size
        b, h, w, h, w = cov.shape
        hw = h * w
        cov = F.pad(cov, 4 * (K // 2,))  # pad v_q
        delta = torch.stack(
            torch.meshgrid(
                torch.arange(-(K // 2), K // 2 + 1), torch.arange(-(K // 2), K // 2 + 1),
                indexing = 'ij'),
            dim=-1,
        )
        positions = torch.stack(
            torch.meshgrid(
                torch.arange(K // 2, h + K // 2), torch.arange(K // 2, w + K // 2),
                indexing = 'ij'),
            dim=-1,
        )
        neighbours = positions[:, :, None, None, :] + delta[None, :, :]
        points = torch.arange(hw)[:, None].expand(hw, K**2)
        local_cov = cov.reshape(b, hw, h + K - 1, w + K - 1)[
            :,
            points.flatten(),
            neighbours[..., 0].flatten(),
            neighbours[..., 1].flatten(),
        ].reshape(b, h, w, K**2)
        return local_cov

    def reshape(self, x):
        return rearrange(x, "b d h w -> b (h w) d")

    def project_to_basis(self, x):
        if self.basis == "fourier":
            return torch.cos(8 * math.pi * self.pos_conv(x))
        elif self.basis == "linear":
            return self.pos_conv(x)
        else:
            raise ValueError(
                "No other bases other than fourier and linear currently im_Bed in public release"
            )

    def get_pos_enc(self, y):
        b, c, h, w = y.shape
        coarse_coords = torch.meshgrid(
            (
                torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=y.device),
                torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=y.device),
            ),
            indexing = 'ij'
        )

        coarse_coords = torch.stack((coarse_coords[1], coarse_coords[0]), dim=-1)[
            None
        ].expand(b, h, w, 2)
        coarse_coords = rearrange(coarse_coords, "b h w d -> b d h w")
        coarse_embedded_coords = self.project_to_basis(coarse_coords)
        return coarse_embedded_coords

    def forward(self, x, y, **kwargs):
        b, c, h1, w1 = x.shape
        b, c, h2, w2 = y.shape
        f = self.get_pos_enc(y)
        b, d, h2, w2 = f.shape
        x, y, f = self.reshape(x.float()), self.reshape(y.float()), self.reshape(f)
        K_xx = self.K(x, x)
        K_yy = self.K(y, y)
        K_xy = self.K(x, y)
        K_yx = K_xy.permute(0, 2, 1)
        sigma_noise = self.sigma_noise * torch.eye(h2 * w2, device=x.device)[None, :, :]
        with warnings.catch_warnings():
            K_yy_inv = torch.linalg.inv(K_yy + sigma_noise)

        mu_x = K_xy.matmul(K_yy_inv.matmul(f))
        mu_x = rearrange(mu_x, "b (h w) d -> b d h w", h=h1, w=w1)
        if not self.no_cov:
            cov_x = K_xx - K_xy.matmul(K_yy_inv.matmul(K_yx))
            cov_x = rearrange(cov_x, "b (h w) (r c) -> b h w r c", h=h1, w=w1, r=h1, c=w1)
            local_cov_x = self.get_local_cov(cov_x)
            local_cov_x = rearrange(local_cov_x, "b h w K -> b K h w")
            gp_feats = torch.cat((mu_x, local_cov_x), dim=1)
        else:
            gp_feats = mu_x
        return gp_feats

class Decoder(nn.Module):
    def __init__(
        self, embedding_decoder, gps, proj, conv_refiner, detach=False, scales="all", pos_embeddings = None,
        num_refinement_steps_per_scale = 1, warp_noise_std = 0.0, displacement_dropout_p = 0.0, gm_warp_dropout_p = 0.0,
        flow_upsample_mode = "bilinear", amp_dtype = torch.float16,
    ):
        super().__init__()
        self.embedding_decoder = embedding_decoder
        self.num_refinement_steps_per_scale = num_refinement_steps_per_scale
        self.gps = gps
        self.proj = proj
        self.conv_refiner = conv_refiner
        self.detach = detach
        if pos_embeddings is None:
            self.pos_embeddings = {}
        else:
            self.pos_embeddings = pos_embeddings
        if scales == "all":
            self.scales = ["32", "16", "8", "4", "2", "1"]
        else:
            self.scales = scales
        self.warp_noise_std = warp_noise_std
        self.refine_init = 4
        self.displacement_dropout_p = displacement_dropout_p
        self.gm_warp_dropout_p = gm_warp_dropout_p
        self.flow_upsample_mode = flow_upsample_mode
        self.amp_dtype = amp_dtype
        
    def get_placeholder_flow(self, b, h, w, device):
        coarse_coords = torch.meshgrid(
            (
                torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device),
                torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device),
            ),
            indexing = 'ij'
        )
        coarse_coords = torch.stack((coarse_coords[1], coarse_coords[0]), dim=-1)[
            None
        ].expand(b, h, w, 2)
        coarse_coords = rearrange(coarse_coords, "b h w d -> b d h w")
        return coarse_coords
    
    def get_positional_embedding(self, b, h ,w, device):
        coarse_coords = torch.meshgrid(
            (
                torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device),
                torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device),
            ),
            indexing = 'ij'
        )

        coarse_coords = torch.stack((coarse_coords[1], coarse_coords[0]), dim=-1)[
            None
        ].expand(b, h, w, 2)
        coarse_coords = rearrange(coarse_coords, "b h w d -> b d h w")
        coarse_embedded_coords = self.pos_embedding(coarse_coords)
        return coarse_embedded_coords

    def forward(self, f1, f2, gt_warp = None, gt_prob = None, upsample = False, flow = None, certainty = None, scale_factor = 1, strict_coarse = False):
        """
        Args:
            strict_coarse: 如果为 True，只运行 GP + TransformerDecoder（scale=16），
                          不运行 ConvRefiner，直接返回粗匹配结果。
                          这是论文定义的"严格粗匹配"：只用 DINO 特征 + Transformer 匹配头。
        """
        coarse_scales = self.embedding_decoder.scales()
        
        # 严格粗匹配模式：只运行 coarse_scales（通常是 [16]）
        if strict_coarse:
            all_scales = [str(s) for s in coarse_scales]
        else:
            all_scales = self.scales if not upsample else ["8", "4", "2", "1"] 
        
        sizes = {scale: f1[scale].shape[-2:] for scale in f1}
        # 获取最粗尺度的大小（严格粗匹配时只有 16）
        coarsest_scale = int(all_scales[0])
        b = f1[coarsest_scale].shape[0]
        device = f1[coarsest_scale].device
        
        # 严格粗匹配模式下，sizes 可能只有 {16: (h, w)}
        if strict_coarse:
            h, w = sizes[coarsest_scale]
        else:
            h, w = sizes[1] if 1 in sizes else sizes[coarsest_scale]
        
        old_stuff = torch.zeros(
            b, self.embedding_decoder.hidden_dim, *sizes[coarsest_scale], device=f1[coarsest_scale].device
        )
        corresps = {}
        if not upsample:
            flow = self.get_placeholder_flow(b, *sizes[coarsest_scale], device)
            certainty = 0.0
        else:
            flow = F.interpolate(
                    flow,
                    size=sizes[coarsest_scale],
                    align_corners=False,
                    mode="bilinear",
                )
            certainty = F.interpolate(
                    certainty,
                    size=sizes[coarsest_scale],
                    align_corners=False,
                    mode="bilinear",
                )
        displacement = 0.0
        for new_scale in all_scales:
            ins = int(new_scale)
            corresps[ins] = {}
            f1_s, f2_s = f1[ins], f2[ins]
            if new_scale in self.proj:
                autocast_device, autocast_enabled, autocast_dtype = get_autocast_params(f1_s.device, str(f1_s)=='cuda', self.amp_dtype)
                with torch.autocast(autocast_device, enabled=autocast_enabled, dtype = autocast_dtype):
                    if not autocast_enabled:
                        f1_s, f2_s = f1_s.to(torch.float32), f2_s.to(torch.float32)
                    f1_s, f2_s = self.proj[new_scale](f1_s), self.proj[new_scale](f2_s)

            if ins in coarse_scales:
                old_stuff = F.interpolate(
                    old_stuff, size=sizes[ins], mode="bilinear", align_corners=False
                )
                gp_posterior = self.gps[new_scale](f1_s, f2_s)
                gm_warp_or_cls, certainty, old_stuff = self.embedding_decoder(
                    gp_posterior, f1_s, old_stuff, new_scale
                )
                
                if self.embedding_decoder.is_classifier:
                    flow = cls_to_flow_refine(
                        gm_warp_or_cls,
                    ).permute(0,3,1,2)
                    corresps[ins].update({"gm_cls": gm_warp_or_cls,"gm_certainty": certainty,}) if self.training else None
                else:
                    corresps[ins].update({"gm_flow": gm_warp_or_cls,"gm_certainty": certainty,}) if self.training else None
                    flow = gm_warp_or_cls.detach()
                
                # ========== 严格粗匹配：在 GP+Transformer 之后立即返回，不跑 ConvRefiner ==========
                if strict_coarse:
                    corresps[ins].update({
                        "certainty": certainty,
                        "flow": flow,
                    })
                    return corresps
                    
            if new_scale in self.conv_refiner:
                corresps[ins].update({"flow_pre_delta": flow}) if self.training else None
                delta_flow, delta_certainty = self.conv_refiner[new_scale](
                    f1_s, f2_s, flow, scale_factor = scale_factor, logits = certainty,
                )                    
                corresps[ins].update({"delta_flow": delta_flow,}) if self.training else None
                displacement = ins*torch.stack((delta_flow[:, 0].float() / (self.refine_init * w),
                                                delta_flow[:, 1].float() / (self.refine_init * h),),dim=1,)
                flow = flow + displacement
                certainty = (
                    certainty + delta_certainty
                )  # predict both certainty and displacement
            corresps[ins].update({
                "certainty": certainty,
                "flow": flow,             
            })
            if new_scale != "1":
                flow = F.interpolate(
                    flow,
                    size=sizes[ins // 2],
                    mode=self.flow_upsample_mode,
                )
                certainty = F.interpolate(
                    certainty,
                    size=sizes[ins // 2],
                    mode=self.flow_upsample_mode,
                )
                if self.detach:
                    flow = flow.detach()
                    certainty = certainty.detach()
            #torch.cuda.empty_cache()                
        return corresps


class RegressionMatcher(nn.Module):
    def __init__(
        self,
        encoder,
        decoder,
        h=448,
        w=448,
        sample_mode = "threshold_balanced",
        upsample_preds = False,
        symmetric = False,
        name = None,
        attenuate_cert = None,
    ):
        super().__init__()
        self.attenuate_cert = attenuate_cert
        self.encoder = encoder
        self.decoder = decoder
        self.name = name
        self.w_resized = w
        self.h_resized = h
        self.og_transforms = get_tuple_transform_ops(resize=None, normalize=True)
        self.sample_mode = sample_mode
        self.upsample_preds = upsample_preds
        self.upsample_res = (14*16*6, 14*16*6)
        self.symmetric = symmetric
        self.sample_thresh = 0.05
            
    def get_output_resolution(self):
        if not self.upsample_preds:
            return self.h_resized, self.w_resized
        else:
            return self.upsample_res
    
    def extract_backbone_features(self, batch, batched = True, upsample = False, dino_only = False):
        x_q = batch["im_A"]
        x_s = batch["im_B"]
        if batched:
            X = torch.cat((x_q, x_s), dim = 0)
            feature_pyramid = self.encoder(X, upsample = upsample, dino_only = dino_only)
        else:
            feature_pyramid = self.encoder(x_q, upsample = upsample, dino_only = dino_only), self.encoder(x_s, upsample = upsample, dino_only = dino_only)
        return feature_pyramid

    def sample(
        self,
        matches,
        certainty,
        num=10000,
    ):
        if "threshold" in self.sample_mode:
            upper_thresh = self.sample_thresh
            certainty = certainty.clone()
            certainty[certainty > upper_thresh] = 1
        matches, certainty = (
            matches.reshape(-1, 4),
            certainty.reshape(-1),
        )
        expansion_factor = 4 if "balanced" in self.sample_mode else 1
        good_samples = torch.multinomial(certainty, 
                          num_samples = min(expansion_factor*num, len(certainty)), 
                          replacement=False)
        good_matches, good_certainty = matches[good_samples], certainty[good_samples]
        if "balanced" not in self.sample_mode:
            return good_matches, good_certainty
        density = kde(good_matches, std=0.1)
        p = 1 / (density+1)
        p[density < 10] = 1e-7 # Basically should have at least 10 perfect neighbours, or around 100 ok ones
        balanced_samples = torch.multinomial(p, 
                          num_samples = min(num,len(good_certainty)), 
                          replacement=False)
        return good_matches[balanced_samples], good_certainty[balanced_samples]

    def forward(self, batch, batched = True, upsample = False, scale_factor = 1, strict_coarse = False, dino_only = False):
        feature_pyramid = self.extract_backbone_features(batch, batched=batched, upsample = upsample, dino_only = dino_only)
        if batched:
            f_q_pyramid = {
                scale: f_scale.chunk(2)[0] for scale, f_scale in feature_pyramid.items()
            }
            f_s_pyramid = {
                scale: f_scale.chunk(2)[1] for scale, f_scale in feature_pyramid.items()
            }
        else:
            f_q_pyramid, f_s_pyramid = feature_pyramid
        corresps = self.decoder(f_q_pyramid, 
                                f_s_pyramid, 
                                upsample = upsample, 
                                **(batch["corresps"] if "corresps" in batch else {}),
                                scale_factor=scale_factor,
                                strict_coarse=strict_coarse)
        
        return corresps

    def forward_symmetric(self, batch, batched = True, upsample = False, scale_factor = 1, strict_coarse = False, dino_only = False):
        feature_pyramid = self.extract_backbone_features(batch, batched = batched, upsample = upsample, dino_only = dino_only)
        f_q_pyramid = feature_pyramid
        f_s_pyramid = {
            scale: torch.cat((f_scale.chunk(2)[1], f_scale.chunk(2)[0]), dim = 0)
            for scale, f_scale in feature_pyramid.items()
        }
        corresps = self.decoder(f_q_pyramid, 
                                f_s_pyramid, 
                                upsample = upsample, 
                                **(batch["corresps"] if "corresps" in batch else {}),
                                scale_factor=scale_factor,
                                strict_coarse=strict_coarse)
        return corresps
    
    def conf_from_fb_consistency(self, flow_forward, flow_backward, th = 2):
        # assumes that flow forward is of shape (..., H, W, 2)
        has_batch = False
        if len(flow_forward.shape) == 3:
            flow_forward, flow_backward = flow_forward[None], flow_backward[None]
        else:
            has_batch = True
        H,W = flow_forward.shape[-3:-1]
        th_n = 2 * th / max(H,W)
        coords = torch.stack(torch.meshgrid(
            torch.linspace(-1 + 1 / W, 1 - 1 / W, W), 
            torch.linspace(-1 + 1 / H, 1 - 1 / H, H), indexing = "xy"),
                             dim = -1).to(flow_forward.device)
        coords_fb = F.grid_sample(
            flow_backward.permute(0, 3, 1, 2), 
            flow_forward, 
            align_corners=False, mode="bilinear").permute(0, 2, 3, 1)
        diff = (coords - coords_fb).norm(dim=-1)
        in_th = (diff < th_n).float()
        if not has_batch:
            in_th = in_th[0]
        return in_th
         
    def to_pixel_coordinates(self, coords, H_A, W_A, H_B = None, W_B = None):
        if coords.shape[-1] == 2:
            return self._to_pixel_coordinates(coords, H_A, W_A) 
        
        if isinstance(coords, (list, tuple)):
            kpts_A, kpts_B = coords[0], coords[1]
        else:
            kpts_A, kpts_B = coords[...,:2], coords[...,2:]
        return self._to_pixel_coordinates(kpts_A, H_A, W_A), self._to_pixel_coordinates(kpts_B, H_B, W_B)

    def _to_pixel_coordinates(self, coords, H, W):
        kpts = torch.stack((W/2 * (coords[...,0]+1), H/2 * (coords[...,1]+1)),axis=-1)
        return kpts
 
    def to_normalized_coordinates(self, coords, H_A, W_A, H_B, W_B):
        if isinstance(coords, (list, tuple)):
            kpts_A, kpts_B = coords[0], coords[1]
        else:
            kpts_A, kpts_B = coords[...,:2], coords[...,2:]
        kpts_A = torch.stack((2/W_A * kpts_A[...,0] - 1, 2/H_A * kpts_A[...,1] - 1),axis=-1)
        kpts_B = torch.stack((2/W_B * kpts_B[...,0] - 1, 2/H_B * kpts_B[...,1] - 1),axis=-1)
        return kpts_A, kpts_B

    def match_keypoints(
        self, x_A, x_B, warp, certainty, return_tuple=True, return_inds=False, max_dist = 0.005, cert_th = 0,
    ):
        x_A_to_B = F.grid_sample(
            warp[..., -2:].permute(2, 0, 1)[None],
            x_A[None, None],
            align_corners=False,
            mode="bilinear",
        )[0, :, 0].mT
        cert_A_to_B = F.grid_sample(
            certainty[None, None, ...],
            x_A[None, None],
            align_corners=False,
            mode="bilinear",
        )[0, 0, 0]
        D = torch.cdist(x_A_to_B, x_B)
        inds_A, inds_B = torch.nonzero(
            (D == D.min(dim=-1, keepdim=True).values)
            * (D == D.min(dim=-2, keepdim=True).values)
            * (cert_A_to_B[:, None] > cert_th)
            * (D < max_dist),
            as_tuple=True,
        )

        if return_tuple:
            if return_inds:
                return inds_A, inds_B
            else:
                return x_A[inds_A], x_B[inds_B]
        else:
            if return_inds:
                return torch.cat((inds_A, inds_B), dim=-1)
            else:
                return torch.cat((x_A[inds_A], x_B[inds_B]), dim=-1)
            
    @torch.inference_mode()
    def match(
        self,
        im_A_input,
        im_B_input,
        *args,
        batched=False,
        device=None,
        early_return_coarse: bool = False,
        early_return_scale: int = 1,
        early_return_sigmoid: bool = True,
        dino_coarse_only: bool = False,
    ):
        """
        RoMa 匹配器的主函数：计算两张图像之间的稠密对应关系
        
        Args:
            im_A_input: Query 图像（文件路径或 PIL Image）
            im_B_input: Reference 图像（文件路径或 PIL Image）
            batched: 是否为批处理模式
            device: 计算设备（GPU/CPU）
            early_return_coarse: 是否在 decoder 跑完后直接返回（跳过后续处理）
            early_return_scale: early_return_coarse 时返回哪个尺度的结果
            early_return_sigmoid: early_return_coarse 时是否对 certainty 做 sigmoid
            dino_coarse_only: **严格粗匹配模式**
                - True: 只使用 DINOv2 特征（不加载/运行 VGG/CNN）
                - 只运行 GP + TransformerDecoder（不运行 ConvRefiner）
                - 返回 scale=16 的输出（H//14 × W//14，如 40×40）
                - 这是论文定义的"严格粗匹配"
        
        Returns:
            warp: 稠密对应关系 [H, W, 4]，格式为 [query_x, query_y, ref_x, ref_y]（归一化坐标）
            certainty: 置信度图 [H, W]，值域 [0, 1]
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # ========== 阶段1: 输入处理 ==========
        # 支持两种输入格式：文件路径（字符串）或已加载的图像（PIL Image / numpy array）
        if isinstance(im_A_input, (str, os.PathLike)):
            im_A = Image.open(im_A_input)
            check_not_i16(im_A)
            im_A = im_A.convert("RGB")
        else:
            check_rgb(im_A_input)
            im_A = im_A_input

        if isinstance(im_B_input, (str, os.PathLike)):
            im_B = Image.open(im_B_input)
            check_not_i16(im_B)
            im_B = im_B.convert("RGB")
        else:
            check_rgb(im_B_input)
            im_B = im_B_input

        symmetric = self.symmetric
        self.train(False)  # 设置为评估模式
        ## 时间统计
        match_start = time.time()

        with torch.no_grad():  # 禁用梯度计算
            # ========== 阶段2: 图像预处理 ==========
            # 单张图像模式：resize 到模型输入尺寸（如 864×864）
            if not batched:
                b = 1
                w, h = im_A.size
                w2, h2 = im_B.size
                ws = self.w_resized  # 模型输入宽度（如 864）
                hs = self.h_resized  # 模型输入高度（如 864）

                # 图像变换：resize + normalize（归一化到 [-1, 1]）
                test_transform = get_tuple_transform_ops(
                    resize=(hs, ws), normalize=True, clahe=False
                )
                im_A, im_B = test_transform((im_A, im_B))
                batch = {"im_A": im_A[None].to(device), "im_B": im_B[None].to(device)}
            else:
                b, c, h, w = im_A.shape
                b, c, h2, w2 = im_B.shape
                assert w == w2 and h == h2, "For batched images we assume same size"
                batch = {"im_A": im_A.to(device), "im_B": im_B.to(device)}
                if h != self.h_resized or self.w_resized != w:
                    warn("Model resolution and batch resolution differ, may produce unexpected results")
                hs, ws = h, w

            finest_scale = 1  # 最精细尺度（全分辨率）
            

            # ========== 严格粗匹配模式 ==========
            # dino_coarse_only=True 时：
            # - 只使用 DINOv2 特征（跳过 VGG/CNN）
            # - 只运行 GP + TransformerDecoder（不运行 ConvRefiner）
            # - 返回 scale=16 的输出（H//14 × W//14）
            if dino_coarse_only:
                if symmetric:
                    corresps = self.forward_symmetric(batch, strict_coarse=True, dino_only=True)
                else:
                    corresps = self.forward(batch, batched=True, strict_coarse=True, dino_only=True)
                
                # 严格粗匹配：直接返回 scale=16 的结果
                scale = 16
                if scale not in corresps:
                    raise KeyError(
                        f"dino_coarse_only expects scale=16 in corresps. Available: {sorted(list(corresps.keys()))}"
                    )
                
                im_A_to_im_B = corresps[scale]["flow"]  # [B, 2, Hs, Ws]
                certainty = corresps[scale]["certainty"]  # [B, 1, Hs, Ws] (logits)
                
                # pack warp
                Hs, Ws = im_A_to_im_B.shape[-2:]
                im_A_coords = torch.meshgrid(
                    (
                        torch.linspace(-1 + 1 / Hs, 1 - 1 / Hs, Hs, device=device),
                        torch.linspace(-1 + 1 / Ws, 1 - 1 / Ws, Ws, device=device),
                    ),
                    indexing="ij",
                )
                im_A_coords = torch.stack((im_A_coords[1], im_A_coords[0]))  # (x, y)
                im_A_coords = im_A_coords[None].expand(im_A_to_im_B.shape[0], 2, Hs, Ws).permute(0, 2, 3, 1)
                
                im_A_to_im_B = im_A_to_im_B.permute(0, 2, 3, 1)  # [B, Hs, Ws, 2]
                certainty = certainty.sigmoid()  # logits → probability
                
                if symmetric:
                    A_to_B, B_to_A = im_A_to_im_B.chunk(2)
                    q_warp = torch.cat((im_A_coords[:b], A_to_B), dim=-1)
                    s_warp = torch.cat((B_to_A, im_A_coords[:b]), dim=-1)
                    warp = torch.cat((q_warp, s_warp), dim=2)
                    certainty = torch.cat(certainty.chunk(2), dim=3)
                else:
                    warp = torch.cat((im_A_coords, im_A_to_im_B), dim=-1)
                
                if batched:
                    return warp, certainty[:, 0]
                else:

                    # warp[0] shape: [Hs, Ws, 4] → need (N, C, H, W) for F.interpolate
                    warp_0 = warp[0].permute(2, 0, 1).unsqueeze(0)  # [1, 4, Hs, Ws]
                    warp_0 = F.interpolate(
                        warp_0,
                        size=(560 // 4, 560 // 4),
                        align_corners=False,
                        mode="bilinear",
                    )
                    warp_0 = warp_0[0].permute(1, 2, 0)  # [140, 140, 4]
                    
                    # certainty[0, 0] shape: [H, W] → need (N, C, H, W) for F.interpolate
                    cert_0 = certainty[0, 0].unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                    cert_0 = F.interpolate(
                        cert_0,
                        size=(560 // 4, 560 // 4),
                        align_corners=False,
                        mode="bilinear",
                    )
                    cert_0 = cert_0[0, 0]  # [140, 140]
                    match_end = time.time()
                    print(f"roma1 coarse match time: {match_end - match_start:.3f} seconds")
                    return warp_0, cert_0
            
            # ========== 正常模式 ==========
            if symmetric:
                # 对称匹配模式：同时计算 A→B 和 B→A 的对应关系
                corresps = self.forward_symmetric(batch)
                
            else:
                # 单向匹配模式：只计算 A→B 的对应关系
                corresps = self.forward(batch, batched=True)

            # ========== 早停：只要粗匹配结果就直接返回 ==========
            # 说明：
            # - 这里的 corresps 已经包含 coarse 阶段 decoder 的所有尺度输出（取决于 decoder.scales）
            # - 默认 early_return_scale=1，与当前代码最终取 corresps[1] 保持一致（输出分辨率为 h_resized×w_resized）
            # - 如果你想要更粗的网格（例如 16），可以传 early_return_scale=16（但下游需要能处理该分辨率）
            if early_return_coarse:
                scale = int(early_return_scale)
                if scale not in corresps:
                    raise KeyError(
                        f"early_return_scale={scale} not in corresps. Available: {sorted(list(corresps.keys()))}"
                    )

                # flow/certainty logits at chosen scale
                im_A_to_im_B = corresps[scale]["flow"]  # [B, 2, Hs, Ws]
                certainty = corresps[scale]["certainty"]  # [B, 1, Hs, Ws] (logits)

                # pack warp in the same format as the original return:
                # warp[..., :2] = query coords, warp[..., 2:] = ref coords (both normalized)
                Hs, Ws = im_A_to_im_B.shape[-2:]
                im_A_coords = torch.meshgrid(
                    (
                        torch.linspace(-1 + 1 / Hs, 1 - 1 / Hs, Hs, device=device),
                        torch.linspace(-1 + 1 / Ws, 1 - 1 / Ws, Ws, device=device),
                    ),
                    indexing="ij",
                )
                im_A_coords = torch.stack((im_A_coords[1], im_A_coords[0]))  # (x, y)
                im_A_coords = im_A_coords[None].expand(im_A_to_im_B.shape[0], 2, Hs, Ws).permute(0, 2, 3, 1)

                im_A_to_im_B = im_A_to_im_B.permute(0, 2, 3, 1)  # [B, Hs, Ws, 2]
                if early_return_sigmoid:
                    certainty = certainty.sigmoid()

                if symmetric:
                    # Split batch into A->B and B->A
                    A_to_B, B_to_A = im_A_to_im_B.chunk(2)
                    # Same coords for both directions
                    q_warp = torch.cat((im_A_coords[: A_to_B.shape[0]], A_to_B), dim=-1)  # [B, Hs, Ws, 4]
                    s_warp = torch.cat((B_to_A, im_A_coords[: B_to_A.shape[0]]), dim=-1)  # [B, Hs, Ws, 4]
                    warp = torch.cat((q_warp, s_warp), dim=2)  # [B, 2*Hs, Ws, 4]
                    # certainty: [B*2, 1, Hs, Ws] -> [B, Hs, 2*Ws] in original code
                    cert2 = certainty.chunk(2)
                    certainty_out = torch.cat((cert2[0], cert2[1]), dim=3)[:, 0]  # [B, Hs, 2*Ws]
                else:
                    warp = torch.cat((im_A_coords, im_A_to_im_B), dim=-1)  # [B, Hs, Ws, 4]
                    certainty_out = certainty[:, 0]  # [B, Hs, Ws]

                if batched:
                    return warp, certainty_out
                else:
                    return warp[0], certainty_out[0]

            # 如果启用上采样，更新目标分辨率
            if self.upsample_preds:
                hs, ws = self.upsample_res  # 更高分辨率（如 1024×1024）

            # ========== 阶段4: Certainty 衰减处理（可选）==========
            # 从粗尺度（16）提取低分辨率置信度，用于后续衰减处理
            if self.attenuate_cert:
                # 从尺度16的置信度上采样到目标尺寸
                low_res_certainty = F.interpolate(
                    corresps[16]["certainty"], size=(hs, ws), align_corners=False, mode="bilinear"
                )
                cert_clamp = 0
                factor = 0.5
                # 衰减处理：降低低分辨率下不确定区域的置信度
                low_res_certainty = factor * low_res_certainty * (low_res_certainty < cert_clamp)

            # ========== 阶段5: 【细匹配】（Fine Matching，可选）==========
            # 先不进这个细匹配
            # 【细匹配】如果启用上采样，在更高分辨率上进行精细匹配
            # 使用粗匹配结果作为初始化，进一步提升匹配精度
            if self.upsample_preds:
                # 保存粗匹配结果，作为细匹配的初始化
                finest_corresps = corresps[finest_scale]
                torch.cuda.empty_cache()  # 清理显存缓存
                
                # 重新加载原始图像，resize 到更高分辨率（upsample_res）
                test_transform = get_tuple_transform_ops(
                    resize=(hs, ws), normalize=True
                )
                if isinstance(im_A_input, (str, os.PathLike)):
                    # 如果是文件路径，重新加载原始图像
                    im_A, im_B = test_transform(
                        (Image.open(im_A_input).convert('RGB'), Image.open(im_B_input).convert('RGB')))
                else:
                    # 如果是已加载的图像，直接使用
                    im_A, im_B = test_transform((im_A_input, im_B_input))

                im_A, im_B = im_A[None].to(device), im_B[None].to(device)
                # 计算尺度因子（用于调整匹配过程中的位移量）
                scale_factor = math.sqrt(self.upsample_res[0] * self.upsample_res[1] / (self.w_resized * self.h_resized))
                
                # 将粗匹配结果传入，作为细匹配的初始化
                batch = {"im_A": im_A, "im_B": im_B, "corresps": finest_corresps}
                
                # 【细匹配】在更高分辨率上再次进行多尺度匹配
                # 这次匹配会使用粗匹配结果作为初始化，在更高分辨率下进一步细化
                if symmetric:
                    corresps = self.forward_symmetric(batch, upsample=True, batched=True, scale_factor=scale_factor)
                else:
                    corresps = self.forward(batch, batched=True, upsample=True, scale_factor=scale_factor)
                # 此时 corresps[1] 包含细匹配的最终结果（在高分辨率下的全分辨率匹配）

            # ========== 阶段6: 提取最终结果 ==========
            # 从最精细尺度（scale=1）提取最终的 flow 和 certainty
            im_A_to_im_B = corresps[finest_scale]["flow"]  # [B, 2, H, W]：每个 query 像素对应的 reference 坐标（归一化）
            # 如果启用了 certainty 衰减，从精细置信度中减去低分辨率置信度
            certainty = corresps[finest_scale]["certainty"] - (low_res_certainty if self.attenuate_cert else 0)
            
            # 如果最精细尺度不是1，需要上采样到目标尺寸
            if finest_scale != 1:
                im_A_to_im_B = F.interpolate(
                    im_A_to_im_B, size=(hs, ws), align_corners=False, mode="bilinear"
                )
                certainty = F.interpolate(
                    certainty, size=(hs, ws), align_corners=False, mode="bilinear"
                )
            
            # 调整维度顺序：[B, 2, H, W] → [B, H, W, 2]
            im_A_to_im_B = im_A_to_im_B.permute(0, 2, 3, 1)
            
            # ========== 阶段7: 构建 Query 图像坐标网格 ==========
            # 创建 query 图像的归一化坐标网格（用于后续组装 warp 结果）
            # 坐标范围：[-1, 1]，格式为 (x, y)
            im_A_coords = torch.meshgrid(
                (
                    torch.linspace(-1 + 1 / hs, 1 - 1 / hs, hs, device=device),  # y 坐标
                    torch.linspace(-1 + 1 / ws, 1 - 1 / ws, ws, device=device),  # x 坐标
                ),
                indexing='ij'
            )
            im_A_coords = torch.stack((im_A_coords[1], im_A_coords[0]))  # 交换顺序为 (x, y)
            im_A_coords = im_A_coords[None].expand(b, 2, hs, ws)  # [B, 2, H, W]
            certainty = certainty.sigmoid()  # logits → 概率 [0, 1]
            im_A_coords = im_A_coords.permute(0, 2, 3, 1)  # [B, H, W, 2]
            
            # ========== 阶段8: 结果验证与修正 ==========
            # 检查 flow 是否超出有效范围 [-1, 1]（归一化坐标的有效范围）
            if (im_A_to_im_B.abs() > 1).any() and True:
                wrong = (im_A_to_im_B.abs() > 1).sum(dim=-1) > 0  # 标记无效匹配
                certainty[wrong[:, None]] = 0  # 将无效匹配的置信度设为 0
            im_A_to_im_B = torch.clamp(im_A_to_im_B, -1, 1)  # 限制在有效范围内
            
            # ========== 阶段9: 组装最终结果 ==========
            if symmetric:
                # 对称匹配模式：同时包含 A→B 和 B→A 的对应关系
                A_to_B, B_to_A = im_A_to_im_B.chunk(2)  # 分离两个方向
                # 组装 A→B：query坐标 + query→ref flow
                q_warp = torch.cat((im_A_coords, A_to_B), dim=-1)  # [B, H, W, 4]
                im_B_coords = im_A_coords
                # 组装 B→A：ref坐标 + ref→query flow
                s_warp = torch.cat((B_to_A, im_B_coords), dim=-1)  # [B, H, W, 4]
                # 垂直拼接：上半部分是 A→B，下半部分是 B→A
                warp = torch.cat((q_warp, s_warp), dim=2)  # [B, 2*H, W, 4]
                certainty = torch.cat(certainty.chunk(2), dim=3)  # 同样拼接 certainty
            else:
                # 单向匹配模式：只包含 A→B 的对应关系
                # 格式：[query_x, query_y, ref_x, ref_y]
                warp = torch.cat((im_A_coords, im_A_to_im_B), dim=-1)  # [B, H, W, 4]
            
            # ========== 阶段10: 返回结果 ==========
            if batched:
                # 批处理模式：返回完整的 batch
                return (
                    warp,  # [B, H, W, 4] 或 [B, 2*H, W, 4]（对称模式）
                    certainty[:, 0]  # [B, H, W] 或 [B, H, 2*W]（对称模式）
                )
            else:
                # 单张图像模式：返回第一张图像的结果
                match_end = time.time()
                print(f"roma1 match time: {match_end - match_start:.3f} seconds")
                return (
                    warp[0],  # [H, W, 4] 或 [2*H, W, 4]（对称模式）
                    certainty[0, 0],  # [H, W] 或 [H, 2*W]（对称模式）
                )
                
    def visualize_warp(self, warp, certainty, im_A = None, im_B = None, 
                       im_A_path = None, im_B_path = None, device = "cuda", symmetric = True, save_path = None, unnormalize = False):
        #assert symmetric == True, "Currently assuming bidirectional warp, might update this if someone complains ;)"
        H,W2,_ = warp.shape
        W = W2//2 if symmetric else W2
        if im_A is None:
            from PIL import Image
            im_A, im_B = Image.open(im_A_path).convert("RGB"), Image.open(im_B_path).convert("RGB")
        if not isinstance(im_A, torch.Tensor):
            im_A = im_A.resize((W,H))
            im_B = im_B.resize((W,H))    
            x_B = (torch.tensor(np.array(im_B)) / 255).to(device).permute(2, 0, 1)
            if symmetric:
                x_A = (torch.tensor(np.array(im_A)) / 255).to(device).permute(2, 0, 1)
        else:
            if symmetric:
                x_A = im_A
            x_B = im_B
        im_A_transfer_rgb = F.grid_sample(
        x_B[None], warp[:,:W, 2:][None], mode="bilinear", align_corners=False
        )[0]
        if symmetric:
            im_B_transfer_rgb = F.grid_sample(
            x_A[None], warp[:, W:, :2][None], mode="bilinear", align_corners=False
            )[0]
            warp_im = torch.cat((im_A_transfer_rgb,im_B_transfer_rgb),dim=2)
            white_im = torch.ones((H,2*W),device=device)
        else:
            warp_im = im_A_transfer_rgb
            white_im = torch.ones((H, W), device = device)
        vis_im = certainty * warp_im + (1 - certainty) * white_im
        if save_path is not None:
            from ..utils import tensor_to_pil
            tensor_to_pil(vis_im, unnormalize=unnormalize).save(save_path)
        return vis_im
