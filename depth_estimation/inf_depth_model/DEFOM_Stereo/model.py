import sys
#sys.path.append('core')
sys.path.insert(0, '/abr/coss32/workspace/depth_estimation/inf_depth_model/DEFOM_Stereo')
import argparse
import glob
import numpy as np
import torch
from tqdm import tqdm
from pathlib import Path
# from depth_estimation.inf_depth_model.DEFOM_Stereo.core.defom_stereo import DEFOMStereo
# from depth_estimation.inf_depth_model.DEFOM_Stereo.core.utils.utils import InputPadder
from core.defom_stereo import DEFOMStereo
from core.utils.utils import InputPadder
from PIL import Image
from matplotlib import pyplot as plt
import time
import warnings


DEVICE = 'cuda'

def load_image(imfile):
    img = np.array(Image.open(imfile)).astype(np.uint8)
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img[None].to(DEVICE)

def depth_estimation(args, output_dir, run_name):
    detect_start = time.time()

    # Suppress specific noisy warnings that come from PyTorch internals or model loading.
    # - torch.load weights_only future warning
    # - autocast deprecation warnings coming from defom_stereo
    # - torch.meshgrid UserWarning about indexing argument
    warnings.filterwarnings("ignore", message="You are using `torch.load` with `weights_only=False`")
    warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.cuda.amp.autocast.*is deprecated.*")
    warnings.filterwarnings("ignore", category=UserWarning, message="torch.meshgrid: in an upcoming release, it will be required to pass the indexing argument.*")

    defaults = dict(
        restore_ckpt="/abr/coss32/workspace/depth_estimation/checkpoints/DEFOM-Stereo/middlebury.pth",
        save_numpy=True,
        output_directory=f"{output_dir}/{run_name}/disparity_map",
        mixed_precision=False,
		left_imgs="./left.png",
		right_imgs="./right.png",
        valid_iters=32,
        scale_iters=8,
        no_img_save=False,
        dinov2_encoder="vitl",
        idepth_scale=0.5,
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=False,
        corr_levels=2,
        corr_radius=4,
        scale_list=[0.125, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
        scale_corr_radius=2,
        n_downsample=2,
        context_norm="batch",
        n_gru_layers=3,
    )

    # vars(args) will override defaults for overlapping keys (i.e., incoming args take precedence)
    merged = {**defaults, **vars(args)}
    args = argparse.Namespace(**merged)

    model = DEFOMStereo(args)
    checkpoint = torch.load(args.restore_ckpt, map_location='cuda')
    if 'model' in checkpoint:
            model.load_state_dict(checkpoint['model'])
    else:
        model.load_state_dict(checkpoint)

    model.to(DEVICE)
    model.eval()

    output_directory = Path(args.output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    
    with torch.no_grad():
        # allow passing either a glob pattern or a directory for left/right inputs
        exts = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff', '*.pfm']

        def collect_images(path_str):
            p = Path(path_str)
            if p.is_dir():
                files = []
                for e in exts:
                    files.extend(glob.glob(str(p / e)))
                return sorted(files)
            # treat as glob pattern otherwise
            return sorted(glob.glob(path_str, recursive=True))

        left_images = collect_images(args.left_imgs)
        right_images = collect_images(args.right_imgs)

        if not left_images or not right_images:
            print(f"[경고] 이미지를 찾을 수 없습니다: left={args.left_imgs}, right={args.right_imgs}")
            return None, 0.0

        # disable tqdm progress bar output in non-interactive/clean runs
        disp_pr = None
        total_time = 0.0
        for (imfile1, imfile2) in tqdm(list(zip(left_images, right_images)), disable=True):
            image1 = load_image(imfile1)
            image2 = load_image(imfile2)

            padder = InputPadder(image1.shape, divis_by=32)
            image1, image2 = padder.pad(image1, image2)

            with torch.no_grad():
                disp_pr = model(image1, image2, iters=args.valid_iters, scale_iters=args.scale_iters, test_mode=True)
            disp_pr = padder.unpad(disp_pr).cpu().squeeze().numpy()
			
            file_stem = 'defom_' + imfile1.split('/')[-1].rsplit('.', 1)[0]
			
            if args.save_numpy:
                np.save(output_directory / f"{file_stem}.npy", disp_pr)
            if not args.no_img_save:
                plt.imsave(output_directory / f"{file_stem}.png", disp_pr, cmap='jet')
            detect_end = time.time()
            total_time = detect_end - detect_start
            return disp_pr, total_time
