import torch
import numpy as np
from PIL import Image

from .base import Matching
from third_party.RoMa.romatch import roma_outdoor, roma_outdoor_dino_coarse_only
from immatch.utils.data_io import load_im_tensor



class RoMa(Matching):
    def __init__(self, args):
        super().__init__()

        # Read optional local weights from args (dict or Namespace)
        def _get(a, k, default=None):
            if isinstance(a, dict):
                return a.get(k, default)
            return getattr(a, k, default)

        weights_path = _get(args, "weights_path")
        dinov2_weights_path = _get(args, "dinov2_weights_path")

        weights_src = dinov2_src = "upstream default"
        weights = None
        dinov2_weights = None


        if weights_path:
            weights = torch.load(weights_path, map_location=self.device)
            weights_src = f"local: {weights_path}"
            print(f"RoMa: loaded local weights from {weights_path}")

        if dinov2_weights_path:
            dinov2_weights = torch.load(dinov2_weights_path, map_location=self.device)
            dinov2_src = f"local: {dinov2_weights_path}"
            print(f"RoMa: loaded local DINOv2 weights from {dinov2_weights_path}")

        # Optional resolutions (keep defaults if not provided)
        coarse_res = _get(args, "coarse_res", 560)
        upsample_res = _get(args, "upsample_res", 864)
        if isinstance(coarse_res, int):
            coarse_res = (coarse_res, coarse_res)
        if isinstance(upsample_res, int):
            upsample_res = (upsample_res, upsample_res)

        # use_coarse_only=True 时：
        # - 只使用 DINOv2 提取特征（不加载 VGG/CNN，节省显存）
        # - 只运行 GP + TransformerDecoder（不运行 ConvRefiner）
        # - 输出分辨率为 H//14 × W//14（如 560→40×40）
        self.use_coarse_only = _get(args, "use_coarse_only", False)
        # early_return_scale: 在指定尺度早停（如 4 → 140×140, 8 → 70×70）
        # 使用完整模型（DINOv2+VGG），但只取 corresps[scale] 的结果，不进 upsample 细匹配
        self.early_return_scale = _get(args, "early_return_scale", None)
        
        if self.use_coarse_only:
            # 使用严格粗匹配版本的模型
            self.model = roma_outdoor_dino_coarse_only(
                device=self.device,
                weights=weights,
                dinov2_weights=dinov2_weights,
                coarse_res=coarse_res,
            )
            self.coarse_res = coarse_res
            self.name = f"RoMa-CoarseOnly"
            print(f"Initialize {self.name}")
            print(f"RoMa weights source: {weights_src}")
            print(f"DINOv2 weights source: {dinov2_src}")
            print(f"RoMa resolutions: coarse={coarse_res}, output grid={coarse_res[0]//14}×{coarse_res[1]//14}")
            print(f"Strict Coarse Mode: DINOv2 only, no VGG/CNN, no ConvRefiner")
            return  # 跳过后面的初始化

        # ========== 正常模式（完整细匹配）==========
        # Initialize RoMa (prefer local weights if provided)
        self.model = roma_outdoor(
            device=self.device,
            weights=weights,
            dinov2_weights=dinov2_weights,
            coarse_res=coarse_res,
            upsample_res=upsample_res,
        )

        self.name = f"RoMa"
        print(f"Initialize {self.name}")
        # Summary of sources and resolutions
        print(f"RoMa weights source: {weights_src}")
        print(f"DINOv2 weights source: {dinov2_src}")
        print(f"RoMa resolutions: coarse={coarse_res}, upsample={upsample_res}")

    def match_pairs(self, im1_path, im2_path):
        W1, H1 = Image.open(im1_path).size
        W2, H2 = Image.open(im2_path).size

        # ========== 粗匹配模式（use_coarse_only=True）==========
        if self.use_coarse_only:
            # 调用 match 时传入 dino_coarse_only=True
            # 输出分辨率为 H//14 × W//14（如 560→40×40）
            matches, certainty = self.model.match(
                im1_path,
                im2_path,
                device=self.device,
                dino_coarse_only=True,
            )
            
            matches, certainty = self.model.sample(matches, certainty, num=5000)
            
            # Intermediate pixel grid used to rescale coordinates to the input images.
            H_grid = self.coarse_res[0] // 4
            W_grid = self.coarse_res[1] // 4
            
            # Convert normalized coordinates to grid pixel coordinates, then scale to original image
            kpts1_grid, kpts2_grid = self.model.to_pixel_coordinates(matches, H_grid, W_grid, H_grid, W_grid)
            
            # Scale up to original image size
            scale_x1 = W1 / W_grid
            scale_y1 = H1 / H_grid
            scale_x2 = W2 / W_grid
            scale_y2 = H2 / H_grid
            
            kpts1 = torch.stack((kpts1_grid[:, 0] * scale_x1, kpts1_grid[:, 1] * scale_y1), dim=1)
            kpts2 = torch.stack((kpts2_grid[:, 0] * scale_x2, kpts2_grid[:, 1] * scale_y2), dim=1)
        
        # ========== 中间尺度模式（early_return_scale=4/8等）==========
        # 完整模型（DINOv2+VGG+ConvRefiner），但在指定尺度早停，不进 upsample
        elif self.early_return_scale is not None:
            matches, certainty = self.model.match(
                im1_path,
                im2_path,
                device=self.device,
                early_return_coarse=True,
                early_return_scale=self.early_return_scale,
            )
            
            matches, certainty = self.model.sample(matches, certainty, num=5000)
            kpts1, kpts2 = self.model.to_pixel_coordinates(matches, H1, W1, H2, W2)

        # ========== 细匹配模式（默认）==========
        else:
            matches, certainty = self.model.match(
                im1_path,
                im2_path,
                device=self.device,
            )

            matches, certainty = self.model.sample(matches, certainty, num=5000) 
            
            # Fine matching: warp is already at high resolution, directly convert to original image size
            kpts1, kpts2 = self.model.to_pixel_coordinates(matches, H1, W1, H2, W2)

        kpts1[:, 0] = torch.clamp(kpts1[:, 0], 0, W1 - 1)
        kpts1[:, 1] = torch.clamp(kpts1[:, 1], 0, H1 - 1)
        kpts2[:, 0] = torch.clamp(kpts2[:, 0], 0, W2 - 1)
        kpts2[:, 1] = torch.clamp(kpts2[:, 1], 0, H2 - 1)
        matches = torch.cat((kpts1, kpts2), dim=1)

        matches = matches.cpu().numpy()
        certainty = certainty.cpu().numpy()  # 返回置信度数组

        return matches, None, None, certainty
