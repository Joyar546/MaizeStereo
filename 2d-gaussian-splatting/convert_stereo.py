import os
import logging
import shutil
import argparse
import numpy as np
import pycolmap
from colmap_read_write_model import read_points3D_binary_real_scale, write_points3D_binary

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Colmap converter")
    parser.add_argument("--no_gpu", action='store_true', help="Disable GPU usage")
    parser.add_argument("--skip_matching", action='store_true', help="Skip feature matching and mapping")
    parser.add_argument("--source_path", "-s", required=True, type=str, help="Path to source data")
    parser.add_argument("--camera", default="PINHOLE", type=str, help="Camera model")
    parser.add_argument("--colmap_executable", default="", type=str, help="Path to COLMAP executable")
    parser.add_argument("--resize", action="store_true", help="Resize images (not implemented in this script but kept for compatibility)")
    parser.add_argument("--magick_executable", default="", type=str, help="Path to ImageMagick executable")
    parser.add_argument("--skip_real_scale", action='store_true', help="Skip real scale adjustment")
    parser.add_argument("--baseline", default=None, type=float, help="Baseline distance for scaling")
    parser.add_argument("--dest_path", "-d", default=None, type=str, help="Destination path for output")
    return parser.parse_args()

def run_colmap_process(args, colmap_command, output_path, use_gpu):
    """Run COLMAP feature extraction, matching, and mapper."""
    os.makedirs(os.path.join(output_path, "sparse"), exist_ok=True)

    # Feature extraction
    feat_extraction_cmd = (
        f'{colmap_command} feature_extractor '
        f'--database_path "{output_path}/database.db" '
        f'--image_path "{args.source_path}/input" '
        f'--ImageReader.single_camera 1 '
        f'--ImageReader.camera_model {args.camera} '
        f'--SiftExtraction.use_gpu {use_gpu}'
    )
    exit_code = os.system(feat_extraction_cmd)
    if exit_code != 0:
        logging.error(f"Feature extraction failed with code {exit_code}. Exiting.")
        exit(exit_code)

    # Feature matching
    feat_matching_cmd = (
        f'{colmap_command} exhaustive_matcher '
        f'--database_path "{output_path}/database.db" '
        f'--SiftMatching.use_gpu {use_gpu}'
    )
    exit_code = os.system(feat_matching_cmd)
    if exit_code != 0:
        logging.error(f"Feature matching failed with code {exit_code}. Exiting.")
        exit(exit_code)

    # Bundle adjustment
    # The default Mapper tolerance is unnecessarily large,
    # decreasing it speeds up bundle adjustment steps.
    mapper_cmd = (
        f'{colmap_command} mapper '
        f'--database_path "{output_path}/database.db" '
        f'--image_path "{args.source_path}/input" '
        f'--output_path "{output_path}/sparse" '
        f'--Mapper.ba_global_function_tolerance=0.000001'
    )
    exit_code = os.system(mapper_cmd)
    if exit_code != 0:
        logging.error(f"Mapper failed with code {exit_code}. Exiting.")
        exit(exit_code)

    # Organize sparse output into a subdirectory '0'
    files = os.listdir(os.path.join(output_path, "sparse"))
    os.makedirs(os.path.join(output_path, "sparse", "0"), exist_ok=True)
    for file in files:
        if file == '0':
            continue
        source_file = os.path.join(output_path, "sparse", file)
        destination_file = os.path.join(output_path, "sparse", "0", file)
        shutil.move(source_file, destination_file)

def copy_images(source_path, output_path):
    """Copy input images to the output images directory."""
    os.makedirs(os.path.join(output_path, "images"), exist_ok=True)
    input_dir = os.path.join(source_path, "input")
    if os.path.exists(input_dir):
        for file in os.listdir(input_dir):
            if file.lower().endswith(('.jpg', '.png', '.jpeg')):
                source_file = os.path.join(input_dir, file)
                destination_file = os.path.join(output_path, "images", file)
                shutil.copy(source_file, destination_file)

def get_camera_center(image):
    """Calculate camera center in world coordinates."""
    R = image.cam_from_world.rotation.matrix()  # 3x3 rotation matrix
    t = image.cam_from_world.translation        # Translation vector
    C = -R.T @ t                                # Camera center position
    return C

def apply_real_scale(args, output_path):
    """Apply real scale to the reconstruction based on baseline."""
    # Reconstruct model path
    model_path = os.path.join(output_path, 'sparse/0')
    
    # Load sparse reconstruction results
    reconstruction = pycolmap.Reconstruction(model_path)
    
    images = reconstruction.images
    
    # Get IDs of the first two images (assuming they are 1 and 2)
    image_ids = sorted(reconstruction.images.keys())
    if len(image_ids) < 2:
        logging.error("Not enough images for scaling.")
        return

    # Assuming the first two images correspond to the stereo pair
    # In some colmap versions or setups, IDs might differ but often sequential if loaded sequentially.
    # The original script hardcoded 1 and 2. Let's try to find IDs 1 and 2 explicitly if they exist, else fallback to first two.
    if 1 in images and 2 in images:
        LEFT_IMAGE = 1
        RIGHT_IMAGE = 2
    else:
        LEFT_IMAGE = image_ids[0]
        RIGHT_IMAGE = image_ids[1]
    
    LEFT_IMAGE_NAME = images[LEFT_IMAGE].name
    RIGHT_IMAGE_NAME = images[RIGHT_IMAGE].name    

    print(f"Left image: {LEFT_IMAGE_NAME} (ID: {LEFT_IMAGE})")
    print(f"Right image: {RIGHT_IMAGE_NAME} (ID: {RIGHT_IMAGE})")

    left_center = get_camera_center(images[LEFT_IMAGE])
    right_center = get_camera_center(images[RIGHT_IMAGE])
    recon_baseline = np.linalg.norm(left_center - right_center)

    if args.baseline is None:
        logging.error("Baseline argument is required for real scaling.")
        return

    scale = args.baseline / recon_baseline
    print(f"Estimated baseline: {recon_baseline} meters")
    print(f"Actual baseline: {args.baseline} meters")
    print(f"Scale factor: {scale}")

    # Backup original files
    shutil.copy(os.path.join(model_path, "images.bin"), os.path.join(model_path, "images.bin.bak"))
    shutil.copy(os.path.join(model_path, "points3D.bin"), os.path.join(model_path, "points3D.bin.bak"))
    
    # Scale camera translation vectors (rotation remains invariant)
    for image_id in reconstruction.images:
        image = reconstruction.images[image_id]
        # Scale the translation part (t_new = t_original * scale)
        scaled_translation = image.cam_from_world.translation * scale
        # Update pose
        reconstruction.images[image_id].cam_from_world.translation = scaled_translation
        
    # Save modified reconstruction (overwriting original files)
    reconstruction.write(model_path)
        
    # Scale all 3D points
    points3D = read_points3D_binary_real_scale(os.path.join(model_path, "points3D.bin"), scale)
    write_points3D_binary(points3D, os.path.join(model_path, "points3D.bin"))
    
    # Validation
    # Reload to verify changes
    reconstruction = pycolmap.Reconstruction(model_path)
    images = reconstruction.images
    left_center = get_camera_center(images[LEFT_IMAGE])
    right_center = get_camera_center(images[RIGHT_IMAGE])
    recon_baseline = np.linalg.norm(left_center - right_center)
    print(f"Final baseline: {recon_baseline} meters")

def main():
    args = parse_args()
    
    colmap_command = '"{}"'.format(args.colmap_executable) if len(args.colmap_executable) > 0 else "colmap"
    use_gpu = 1 if not args.no_gpu else 0
    output_path = args.dest_path if args.dest_path is not None else args.source_path
    
    os.makedirs(output_path, exist_ok=True)

    if not args.skip_matching:
        run_colmap_process(args, colmap_command, output_path, use_gpu)

    # Copy images to output directory
    copy_images(args.source_path, output_path)

    if not args.skip_real_scale:
        apply_real_scale(args, output_path)

    print("Done.")

if __name__ == "__main__":
    main()
