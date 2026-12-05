# skypin

Skypin matches UAV query images with georeferenced reference maps using RoMa or Efficient LoFTR, then estimates target locations with homography or ray-tracing methods.

## Run

Create and activate the Conda environment from the project root:

```bash
PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cu128 conda env create -f roma.yml
conda activate crop2loc
mkdir -p pretrained/roma pretrained/eloftr
```

Download the required model weights into the paths below. RoMa is selected by default and requires its matcher and DINOv2 weights. ELoFTR requires its checkpoint.

| Model | Path | Download |
|---|---|---|
| RoMa matcher | `pretrained/roma/minima_roma.pth` | [MINIMA RoMa](https://github.com/LSXI7/storage/releases/download/MINIMA/minima_roma.pth) |
| DINOv2 feature extractor | `pretrained/roma/dinov2_vitl14_pretrain.pth` | [DINOv2 ViT-L/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth) |
| ELoFTR matcher | `pretrained/eloftr/minima_eloftr.ckpt` | [MINIMA ELoFTR](https://github.com/LSXI7/storage/releases/download/MINIMA/minima_eloftr.ckpt) |

The default configuration runs RoMa on the included `scene1` thermal sample. From the project root, run:

```bash
python run_base.py
```

To use ELoFTR, set `selected_methods` to `['eloftr']` in `target_config/config_duibi_crop.yml`. The script prompts for confirmation before starting. Results are written under `output/result_homography/` and `output/result_raytrace/`.

## License

Original Skypin code is licensed under the [MIT License](LICENSE). This license applies to the project’s original code. Sample images, annotations, and map data are subject to the terms and permissions of their respective rights holders. Third-party source code and pretrained weights are governed by their respective licenses.

- [Image Matching Toolbox license and attribution](LICENSES/image-matching-toolbox-MIT.txt)
- [RoMa license](third_party/RoMa/LICENSE)
- [DINOv2 license](https://github.com/facebookresearch/dinov2/blob/main/LICENSE)
- [Efficient LoFTR license](third_party/eloftr/LICENSE)
- [MINIMA project and pretrained weights](https://github.com/LSXI7/MINIMA)
