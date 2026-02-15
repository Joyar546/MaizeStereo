import os
import numpy as np
from gs2mesh_utils.colmap_utils import poses_from_file
from gs2mesh_utils.transformation_utils import (rotm2eul, eul2rotm, 
                                             intrinsic_from_camera_params, 
                                             RT_from_rot_pos)
from gs2mesh_utils.third_party.colmap_runner.utils.read_write_model import read_cameras_binary
from scipy.optimize import least_squares

def get_left_cameras_from_colmap(colmap_dir, baseline_percentage=5, scene_360=False):
    """
    直接从COLMAP目录获取左相机参数
    
    参数:
        colmap_dir (str): COLMAP稀疏重建目录路径(包含sparse/0/)
        baseline_percentage (float): 基线长度占场景半径的百分比(默认5%)
        scene_360 (bool): 是否为360度场景(影响基线计算方式)
    
    返回:
        list: 左相机参数列表，每个元素是包含相机参数的字典
    """
    # 1. 读取COLMAP相机位姿
    poses = poses_from_file(os.path.join(colmap_dir, 'sparse', '0', 'images.bin'))
    
    # 2. 计算相机位置和旋转
    poses_inv = [np.linalg.inv(np.vstack((pose, np.array([0, 0, 0, 1])))) for pose in poses]
    camera_rotations = [rotm2eul(pose[:3, :3]) for pose in poses_inv]
    
    # 调整旋转矩阵坐标系
    for i in range(len(camera_rotations)):
        rotation = eul2rotm(camera_rotations[i])
        rotation[:, 1:] *= -1
        camera_rotations[i] = rotm2eul(rotation)
    
    camera_locations = [pose[:3, 3].tolist() for pose in poses_inv]
    
    # 3. 读取相机内参
    camera_params = read_cameras_binary(os.path.join(colmap_dir, 'sparse', '0', 'cameras.bin'))
    camera_params_indices = sorted(list(camera_params.keys()))
    camera_params = [{
        'width': camera_params[i].width,
        'height': camera_params[i].height,
        'fx': camera_params[i].params[0],
        'fy': camera_params[i].params[0 if camera_params[i].model == 'SIMPLE_RADIAL' else 1],
        'cx': camera_params[i].params[1 if camera_params[i].model == 'SIMPLE_RADIAL' else 2],
        'cy': camera_params[i].params[2 if camera_params[i].model == 'SIMPLE_RADIAL' else 3]
    } for i in camera_params_indices]
    
    # 如果相机参数数量与位姿数量不匹配，使用第一个相机参数
    if len(camera_params) != len(camera_locations):
        camera_params = [camera_params[0]] * len(camera_locations)
    
    # 4. 计算基线长度
    ts = np.array(camera_locations)
    if scene_360:
        radius = np.median(np.linalg.norm(ts - ts.mean(axis=0), axis=1))
    else:
        x_m, y_m, z_m = np.mean(ts, axis=0)
        residuals = lambda params: np.sqrt(
            (ts[:, 0] - params[0])**2 + 
            (ts[:, 1] - params[1])**2 + 
            (ts[:, 2] - params[2])**2) - params[3]
        result = least_squares(residuals, np.array([x_m, y_m, z_m, 1.0]))
        radius = result.x[3]
    
    baseline = radius * (baseline_percentage / 100)
    
    # 5. 构建左相机参数列表
    left_cameras = []
    for i in range(len(camera_locations)):
        cam_params = camera_params[i]
        left_cameras.append({
            'rot': tuple(camera_rotations[i].tolist()),
            'pos': tuple(camera_locations[i]),
            'width': cam_params['width'],
            'height': cam_params['height'],
            'fx': float(cam_params['fx']),
            'fy': float(cam_params['fy']),
            'cx': float(cam_params['cx']),
            'cy': float(cam_params['cy']),
            'intrinsic': intrinsic_from_camera_params(cam_params),
            'extrinsic': RT_from_rot_pos(
                tuple(camera_rotations[i]), 
                tuple(camera_locations[i])),
            'baseline': baseline
        })
    
    return left_cameras