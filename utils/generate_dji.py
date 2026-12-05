import numpy as np
from scipy.spatial.transform import Rotation
import os
import itertools

from immatch.utils.transform import *

def w2c_to_c2w(rot_matrix_w2c, trans_w2c):
    """
    Convert world-to-camera pose to camera-to-world pose
    Args:
        quat_w2c: quaternion in w,x,y,z format for w2c rotation
        trans_w2c: translation vector for w2c
    Returns:
        quat_c2w: quaternion in w,x,y,z format for c2w rotation
        trans_c2w: translation vector for c2w
    """
    
    # Inverse rotation is transpose
    rot_matrix_c2w = rot_matrix_w2c.T
    
    # Inverse translation: -R.T @ t
    trans_c2w = -rot_matrix_c2w @ trans_w2c
    
    # Convert back to quaternion
    rot_c2w = Rotation.from_matrix(rot_matrix_c2w)
    quat_c2w_scipy = rot_c2w.as_quat(canonical=True)  # Returns x,y,z,w
    
    # Convert back to w,x,y,z format
    quat_c2w = np.array([quat_c2w_scipy[3], quat_c2w_scipy[0], quat_c2w_scipy[1], quat_c2w_scipy[2]])
    
    return quat_c2w, trans_c2w


def generate_dji_seed(q_intrinsic, q_prior_pose, q_name, osg_angle,
    x_interval,  # interval in meters for X axis
    y_interval,  # interval in meters for Y axis
    z_interval,  # interval in meters for Z axis
    yaw_interval,  # interval in degrees for yaw angle
    num_x_samples,  # number of samples in X direction (should be odd number)
    num_y_samples,  # number of samples in Y direction (should be odd number)
    num_z_samples,  # number of samples in Z direction (should be odd number)
    num_yaw_samples):

    for name, num in [("num_x_samples", num_x_samples), 
                     ("num_y_samples", num_y_samples),
                     ("num_z_samples", num_z_samples),
                     ("num_yaw_samples", num_yaw_samples)]:
        if num % 2 == 0:
            raise ValueError(f"{name} should be an odd number")
    
    # Generate sampling points
    x_samples = np.linspace(-x_interval * (num_x_samples // 2), 
                          x_interval * (num_x_samples // 2), 
                          num_x_samples)
    y_samples = np.linspace(-y_interval * (num_y_samples // 2), 
                          y_interval * (num_y_samples // 2), 
                          num_y_samples)
    z_samples = np.linspace(-z_interval * (num_z_samples // 2),
                          z_interval * (num_z_samples // 2),
                          num_z_samples)
    yaw_samples = np.linspace(-yaw_interval * (num_yaw_samples // 2), 
                            yaw_interval * (num_yaw_samples // 2), 
                            num_yaw_samples)
    
    rot_matrix_w2c, trans_w2c = q_prior_pose[:3, :3], q_prior_pose[:3, 3]
    quat_c2w, trans_c2w = w2c_to_c2w(rot_matrix_w2c, trans_w2c)

    reference_pose = {}
    reference_intrinsic = {}
    reference_yaw = {}
    
    # Generate all combinations of x, y, z and yaw
    for i, (x, y, z, yaw) in enumerate(itertools.product(x_samples, y_samples, z_samples, yaw_samples)):
        # Apply translation offset
        new_trans_c2w = trans_c2w.copy()
        new_euler = osg_angle.copy()
        new_trans_c2w[0] += x  # X offset
        new_trans_c2w[1] += y  # Y offset
        new_trans_c2w[2] += z  # Z offset
        t_c2w = new_trans_c2w

        new_euler[0] += yaw 
        # print(new_euler[0], new_euler[1], new_euler[2])
        # ret = Rotation.from_euler('zxy', [new_euler[0], float(90-new_euler[1]), new_euler[2]], degrees=True)
        ret = Rotation.from_euler('xyz', [new_euler[1]-90, float(new_euler[2]), -new_euler[0]], degrees=True)
        new_rot_c2w = ret.as_matrix()
        # qw, qx, qy, qz = rotmat2qvec(new_rot_c2w)
        # q = [qx,qy,qz,qw]
        # new_rot_c2w = np.asmatrix(qvec2rotmat(q))
        # new_left2right = np.diag([1, -1,-1])
        # new_rot_c2w = new_rot_c2w @ new_left2right

       
        # new_rot_c2w = Rotation.from_euler('xyz', new_euler, degrees=True).as_matrix()

        T = np.identity(4)
        T[:3, :3] = new_rot_c2w.T
        T[:3, 3] = -new_rot_c2w.T @ t_c2w
        # T[:3, :3] = rot_matrix_w2c
        # T[:3, 3] = -rot_matrix_w2c @ t_c2w


        name = f"{q_name}_{i}"
        reference_pose[name] = T
        reference_intrinsic[name] = q_intrinsic
        reference_yaw[name] = new_euler[0]

    return reference_pose, reference_intrinsic, reference_yaw