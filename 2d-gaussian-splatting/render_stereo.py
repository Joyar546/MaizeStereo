# -*- coding: utf-8 -*-
# Render stereo images and disparity maps. Inputs required: -m gs_model_path -s dataset_path

import torch
import os
import sys
from tqdm import tqdm
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from utils.renderer_utils import Renderer
except ImportError:
    print("Could not import Renderer from gs2mesh_utils.renderer_utils or utils.renderer_utils")
    raise

def setup_parser():
    """Set up command line argument parser."""
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output_path", default=None, type=str, help="Output path for rendering")
    return parser

def configure_args(args):
    """Configure additional arguments for rendering."""
    # General params
    args.colmap_name = 'sparse' # Name of the directory with the COLMAP sparse model
    args.dataset_name = os.path.basename(args.source_path) # Name of the dataset folder
    args.experiment_folder_name = None # Name of the experiment folder
    
    print("Rendering " + args.model_path)

    # Gaussian Splatting parameters
    args.GS_iterations = 30000  # Number of Gaussian Splatting iterations
    args.GS_white_background = False  # Use white background in Gaussian Splatting

    # Renderer parameters
    args.renderer_baseline_absolute = 0.06  # Absolute value of the renderer baseline (None uses renderer_baseline_percentage of scene radius)
    # args.renderer_baseline_percentage = 20.0  # Percentage value of the renderer baseline
    args.renderer_scene_360 = True # Scene is a 360 scene
    args.renderer_folder_name = None  # Name of the renderer folder (None uses the colmap name)
    args.renderer_save_json = True  # Save renderer data to JSON
    args.renderer_sort_cameras = False  # Sort cameras in the renderer (True if using unordered set of views)

    # TSDF parameters (Used in visualize_poses)
    args.TSDF_min_depth_baselines = 4  # Minimum depth baselines in TSDF
    args.TSDF_max_depth_baselines = 20  # Maximum depth baselines in TSDF
    
    return args

def main():
    parser = setup_parser()
    args = get_combined_args(parser)
    args = configure_args(args)
    
    base_dir = os.path.abspath(os.getcwd())
    colmap_dir = os.path.abspath(os.path.join(base_dir, args.source_path))
    
    if args.output_path:
        train_dir = args.output_path
    else:
        train_dir = os.path.join(args.model_path, 'train', "stereo")
    
    renderer = Renderer(base_dir, 
                    colmap_dir,
                    train_dir,
                    args)
    
    renderer.prepare_renderer()
    
    left_dir = os.path.join(train_dir, "left")
    right_dir = os.path.join(train_dir, "right")
    disp_left_dir = os.path.join(train_dir, "disparity")
    disp_left_vis_dir = os.path.join(train_dir, "disparity_vis")
    os.makedirs(left_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)
    os.makedirs(disp_left_dir, exist_ok=True)
    os.makedirs(disp_left_vis_dir, exist_ok=True)

    # Render left and right views, and disparity maps
    with torch.no_grad():
        prev_flows = {'LR': None, 'RL': None}
        # Iterate over left cameras
        for camera_number, left_camera in enumerate(tqdm(renderer.left_cameras)):
            if camera_number % 2 == 1:
                continue  # Skip odd numbered images (assuming even indices are left images/primary views we want)
            
            baseline = renderer.baseline
            # output_dir = renderer.render_folder_name(camera_number)
            renderer.render_image_pair_custom(train_dir, camera_number, baseline, visualize=False)

if __name__ == "__main__":
    main()
