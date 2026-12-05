import cv2
import numpy as np
import torch
import os
from immatch.localize.localize import QueryLocalizer   

def interpolate_depth(pos, depth):
        ids = torch.arange(0, pos.shape[0])
        if depth.ndim != 2:
            if depth.ndim == 3:
                depth = depth[:,:,0]
            else:
                raise Exception("Invalid depth image!")
        h, w = depth.size()
        
        i = pos[:, 0]
        j = pos[:, 1]

        i_top_left = torch.clamp(torch.floor(i).long(), 0, h - 1)
        j_top_left = torch.clamp(torch.floor(j).long(), 0, w - 1)

        i_top_right = torch.clamp(torch.floor(i).long(), 0, h - 1)
        j_top_right = torch.clamp(torch.ceil(j).long(), 0, w - 1)

        i_bottom_left = torch.clamp(torch.ceil(i).long(), 0, h - 1)
        j_bottom_left = torch.clamp(torch.floor(j).long(), 0, w - 1)

        i_bottom_right = torch.clamp(torch.ceil(i).long(), 0, h - 1)
        j_bottom_right = torch.clamp(torch.ceil(j).long(), 0, w - 1)
        
        valid_top_left = torch.min(i_top_left >= 0, j_top_left >= 0)
        valid_top_right = torch.min(i_top_right >= 0, j_top_right < w)
        valid_bottom_left = torch.min(i_bottom_left < h, j_bottom_left >= 0)
        valid_bottom_right = torch.min(i_bottom_right < h, j_bottom_right < w)

        valid_corners = torch.min(
            torch.min(valid_top_left, valid_top_right),
            torch.min(valid_bottom_left, valid_bottom_right)
        )

        i_top_left = i_top_left[valid_corners]
        j_top_left = j_top_left[valid_corners]

        i_top_right = i_top_right[valid_corners]
        j_top_right = j_top_right[valid_corners]

        i_bottom_left = i_bottom_left[valid_corners]
        j_bottom_left = j_bottom_left[valid_corners]

        i_bottom_right = i_bottom_right[valid_corners]
        j_bottom_right = j_bottom_right[valid_corners]

        # Valid depth
        valid_depth = torch.min(
            torch.min(
                depth[i_top_left, j_top_left] > 0,
                depth[i_top_right, j_top_right] > 0
            ),
            torch.min(
                depth[i_bottom_left, j_bottom_left] > 0,
                depth[i_bottom_right, j_bottom_right] > 0
            )
        )

        i_top_left = i_top_left[valid_depth]
        j_top_left = j_top_left[valid_depth]

        i_top_right = i_top_right[valid_depth]
        j_top_right = j_top_right[valid_depth]

        i_bottom_left = i_bottom_left[valid_depth]
        j_bottom_left = j_bottom_left[valid_depth]

        i_bottom_right = i_bottom_right[valid_depth]
        j_bottom_right = j_bottom_right[valid_depth]
        # vaild index
        ids = ids.to(valid_depth.device)
        ids = ids[valid_depth]
        
        i = i[ids]
        j = j[ids]
        dist_i_top_left = i - i_top_left.double()
        dist_j_top_left = j - j_top_left.double()
        w_top_left = (1 - dist_i_top_left) * (1 - dist_j_top_left)
        w_top_right = (1 - dist_i_top_left) * dist_j_top_left
        w_bottom_left = dist_i_top_left * (1 - dist_j_top_left)
        w_bottom_right = dist_i_top_left * dist_j_top_left

        #depth is got from interpolation
        interpolated_depth = (
            w_top_left * depth[i_top_left, j_top_left] +
            w_top_right * depth[i_top_right, j_top_right] +
            w_bottom_left * depth[i_bottom_left, j_bottom_left] +
            w_bottom_right * depth[i_bottom_right, j_bottom_right]
        )

        pos = torch.cat([i.view(1, -1), j.view(1, -1)], dim=0)

        return [interpolated_depth, pos, ids]
    

def get_3d_points(K, pose, depth_path, points_2d):
    """
    Calculate 3D points from 2D points using depth and camera parameters
    Args:
        K: 3x3 intrinsic matrix
        pose: 4x4 camera pose matrix (w2c)
        depth_path: path to depth image
        points_2d: Nx2 array of 2D points
    Returns:
        points_3d: Nx3 array of 3D points in world coordinates
    """
    # Read depth
    ext = os.path.splitext(depth_path)[-1].lower()
    if ext == '.exr':
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
    elif ext == '.npy':
        depth = np.load(depth_path)
    
    # import pdb;pdb.set_trace()
    # Convert to torch tensors
    K = torch.tensor(K)
    pose = torch.tensor(pose)
    points_2d = torch.tensor(points_2d)
    depth = torch.tensor(depth)
    
    
    # Get interpolated depth for each point
    interpolated_depth, _, valid = interpolate_depth(
        points_2d[:,[1,0]],  # Switch x,y for depth interpolation
        depth
    )
    import pdb;pdb.set_trace()
    # Back-project to 3D
    points_2d_valid = points_2d[valid]
    depth_valid = interpolated_depth
    
    # Make homogeneous coordinates
    points_2d_h = torch.cat([points_2d_valid, depth_valid.unsqueeze(-1) * torch.ones_like(points_2d_valid[:,[0]])], dim=-1)
    # import pdb;pdb.set_trace()
    # Back-project to camera coordinates
    points_3d_cam = torch.linalg.inv(K) @  points_2d_h.T
    
    # Transform to world coordinates
    points_3d_cam = torch.cat([points_3d_cam, torch.ones_like(points_3d_cam[[0]])], dim=0)
    points_3d_world = torch.linalg.inv(pose) @ points_3d_cam
    # import pdb;pdb.set_trace()
    
    return points_3d_world[:3].T.cpu().numpy(), valid.cpu().numpy()

def target_localization(qname, ori_path, imgr_path, matches, q_intrinsic, r_intrinsic, q_pose, r_pose, q_depth, t_depth, save_path, f_txt):
    """
    Interactive target localization using selected matching points
    Args:
        qname: query image name
        ori_path: path to query image
        imgr_path: path to reference image
        matches: Nx4 array of matching points (x1,y1,x2,y2)
        q_intrinsic: query image intrinsic matrix
        r_intrinsic: reference image intrinsic matrix
        r_pose: reference image pose matrix
        q_pose: query image pose matrix
        q_depth: query image depth path
        t_depth: target image depth path
        save_path: path to save visualization image
        f_txt: file handle to save point distances
    """
    # 1. 读取并显示图像
    img1 = cv2.imread(ori_path)
    img2 = cv2.imread(imgr_path)
    if img1 is None or img2 is None:
        print(f"Error reading images:\n{ori_path}\n{imgr_path}")
        return

    # import pdb;pdb.set_trace()    
    # 2. 创建并显示拼接图像
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    vis = np.concatenate([img1, img2], axis=1)
    
    # 3. 随机选择20个匹配点
    if len(matches) > 20:
        indices = np.random.choice(len(matches), 20, replace=False)
        matches = matches[indices]
    
    # 4. 在图像上绘制匹配点和编号
    for idx, (x1, y1, x2, y2) in enumerate(matches):
        # 左图上的点
        pt1 = (int(x1), int(y1))
        cv2.circle(vis, pt1, 5, (0, 255, 0), -1)  # 绿色圆点
        cv2.putText(vis, str(idx), (pt1[0]+5, pt1[1]+5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)  # 红色数字
        
        # 右图上的点
        # pt2 = (int(x2 + w1), int(y2))
        pt2 = (int(x1 + w1), int(y1))
        cv2.circle(vis, pt2, 5, (0, 255, 0), -1)
        cv2.putText(vis, str(idx), (pt2[0]+5, pt2[1]+5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # 连接线
        cv2.line(vis, pt1, pt2, (255, 0, 0), 1)  # 蓝色连接线
    
    # 5. 保存可视化图像
    os.makedirs(save_path, exist_ok=True)
    vis_path = os.path.join(save_path, f"{qname}.jpg")
    cv2.imwrite(vis_path, vis)
    
    # 6. 显示图像
    cv2.namedWindow('Matches', cv2.WINDOW_NORMAL)
    cv2.imshow('Matches', vis)
    cv2.waitKey(0)  # 等待按键
    cv2.destroyAllWindows()
    
    # 7. 等待用户输入
    print("\nEnter match indices separated by spaces (e.g. '1 5 7'), or 'q' to quit:")
    user_input = input().strip()
    
    if user_input.lower() == 'q':
        return
        
    try:
        # 处理用户输入的索引
        indices = [int(i) for i in user_input.split()]
        selected_matches = matches[indices]
        
        # 计算3D点
        points_3d_q, valid_q = get_3d_points(
            q_intrinsic, 
            q_pose,
            q_depth,
            selected_matches[:, :2]
        )
        
        points_3d_r, valid_r = get_3d_points(
            r_intrinsic,
            r_pose,
            t_depth,
            selected_matches[:, :2]
        )
        
        # 只计算x和y的距离
        # import pdb;pdb.set_trace()
        
        # 保存到txt文件
        for idx, dist in enumerate(range(points_3d_q.shape[0])):
            print(points_3d_q.shape[0])
            distances_2d = np.linalg.norm(points_3d_q[idx, :2] - points_3d_r[idx, :2])
            f_txt.write(f"{qname} {indices[idx]} {distances_2d:.6f}\n")
            print(f"Point pair {indices[idx]}: {distances_2d:.3f} meters (XY distance)")
            
    except (ValueError, IndexError) as e:
        print("Invalid input. Please enter valid match indices.")