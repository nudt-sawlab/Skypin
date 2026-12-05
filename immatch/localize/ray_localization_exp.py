from pathlib import Path
from osgeo import gdal
import numpy as np
import cv2
from scipy.ndimage import map_coordinates
import torch
import json
from immatch.localize.target_localize import get_3d_points

def read_DSM_config(ref_dsm):
    # 读取DSM
   
    # dataset = gdal.Open(ref_dsm)
    # band = dataset.GetRasterBand(1)
    # geotransform = dataset.GetGeoTransform()
    # area = band.ReadAsArray()

    # # 屏蔽无效值（-9999），仅保留有效高程进行 min 统计
    # valid_mask = (area > 0) & (area < 10000)
    # if not np.any(valid_mask):
    #     raise ValueError("DSM 无有效高程值，检查是否全为 -9999")
    
    # area_minZ = 20
    # # np.min(area[valid_mask])

    # print("data size:", band.XSize, "x", band.YSize)
    # print("area_minZ (valid minimum elevation):", area_minZ)

    # dataset = None
   
    dataset = gdal.Open(ref_dsm)
    if dataset is None:
        raise ValueError(f"Cannot open DSM file: {ref_dsm}")
        
    band = dataset.GetRasterBand(1)
    dsm = band.ReadAsArray()
    geotransform = dataset.GetGeoTransform()
    dataset = None
    return dsm, geotransform
    # return geotransform, area, area_minZ

def sample_points_on_line(line_equation, num_sample, x_minmax):
    # 根据斜截式计算 y 范围
    # y_min, y_max = (-A/B)*x_min - (C/B), (-A/B)*x_max - (C/B)
    A, B, C = line_equation[0], line_equation[1], line_equation[2]
    x_min, x_max = x_minmax[0], x_minmax[1]

    # 在 y 范围内均匀采样 num_points 个点 
    # 采样需要使用二分法
    x = np.linspace(x_min, x_max, num_sample)
    y = (-A/B)*x - (C/B)
    # y = np.linspace(y_min, y_max, num_points)

    return x, y

def pixel_to_world_coordinate(K,R,t,u,v):

    # 将2D像素坐标转换为相机坐标系下的坐标
    p_camera = np.array([[u], [v], [1]])
    p_camera = np.linalg.inv(K).dot(p_camera)

    # 将相机坐标系下的坐标转换为世界坐标系下的坐标
    p_world = R.dot(p_camera) + t

    return p_world


def find_z(ray_eqn, points):
    """
    计算投影直线上的点在射线方程中对应的Z值
    :param ray_eqn: 射线方程
    :param points: 投影直线上的点的平面坐标 (x,y)
    :return: Z值列表
    """
    # 计算k值
    k = (points[0] - ray_eqn(0)[0]) / (ray_eqn(1)[0] - ray_eqn(0)[0])
    # z_values = (-d-a*x-b*y)/c
    
    # 计算Z值
    z_values = [ray_eqn(k_i)[2] for k_i in k]
    
    return z_values

def pixel_to_world(K, pose_w2c, uv, target_z):
    u, v = uv
    K_inv = np.linalg.inv(K)
    dir_cam = K_inv @ np.array([u, v, 1.0])
    dir_cam = dir_cam / np.linalg.norm(dir_cam)

    R = pose_w2c[:3, :3]
    t = pose_w2c[:3, 3]
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t

    ray_dir = c2w[:3, :3] @ dir_cam
    cam_center = c2w[:3, 3]
    scale = (target_z - cam_center[2]) / ray_dir[2]
    world_pt = cam_center + ray_dir * scale
    return world_pt

def line_equation_2d(x1, y1, x2, y2):
    A = y2 - y1
    B = x1 - x2
    C = x2 * y1 - x1 * y2
    return [A, B, C]

def line_equation(A, B, Z):
    """
    计算射线和投影直线的方程
    :param A: A点坐标 (x,y,z)
    :param B: B点坐标 (x1,y1,z1)
    :param Z: 平面Z的值
    :return: 射线方程和投影直线方程
    """
    # 计算射线方程
    x, y, z = A
    x1, y1, z1 = B
    t = np.array([x1 - x, y1 - y, z1 - z])
    ray = lambda k: np.array([x, y, z]) + k * t

    # 计算投影直线方程
    k = (Z - z) / t[2]
    projection = ray(k)[:2]

    return ray, projection

def intersection(ray_eqn, Z):
    """
    计算射线与平面Z的交点
    :param ray_eqn: 射线方程
    :param Z: 平面Z的值
    :return: 交点坐标
    """
    # 计算k值
    k = (Z - ray_eqn(0)[2]) / (ray_eqn(1)[2] - ray_eqn(0)[2])
    
    # 计算交点坐标
    intersection_point = ray_eqn(k)
    
    return intersection_point

def geo_coords_to_array_index(x, y, geotransform):
    x_origin, x_pixel_size, _, y_origin, _, y_pixel_size = geotransform
    # print(x_origin, x_pixel_size, y_origin, y_pixel_size)
    col = ((x - x_origin) / x_pixel_size).astype(int)
    row = ((y - y_origin) / y_pixel_size).astype(int)
    return row, col

def interpolate_along_line(area, x, y, num_points):
    
    sample_values = map_coordinates(area, [y, x], order=1)

    # 将采样点对应的像素值重新排列成num_samples长度的数组
    sample_array = sample_values.reshape((num_points,))

    return sample_array

def caculate_predictXYZ(K, pose, objPixelCoords, geotransform, area, num_sample, area_minZ):

   
    R = pose[:3, :3]
    t = pose[:3, 3]
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t

    R = c2w[:3, :3]
    t = c2w[:3, 3].reshape([3,1])

    # import pdb;pdb.set_trace()

    target = pixel_to_world_coordinate(K,R,t,objPixelCoords[0],objPixelCoords[1])

    ray_eqn, projection_eqn = line_equation(t, target, area_minZ)
    line2D_abcd = line_equation_2d(t[0], t[1], target[0], target[1])
    # print(projection_eqn, line2D_abcd)
    

    intersection_point = intersection(ray_eqn, area_minZ)
    x_minmax = [t[0],intersection_point[0]]

    # 直线采样
    x, y = sample_points_on_line(line2D_abcd, num_sample, x_minmax)

    # DSM采样,先将xy对应的地理信息坐标索引求到
    row, col = geo_coords_to_array_index(x, y, geotransform)
    sampleHeight = interpolate_along_line(area, col ,row, num_sample)

    #得到三维直线上的z值
    z_values = find_z(ray_eqn,[x, y])
    z_values = torch.tensor(z_values)
    z_values = z_values.squeeze()

    #寻找最近点
    sampleHeight = torch.tensor(sampleHeight)
    abs_x = torch.abs(z_values - sampleHeight)
    min_val, min_idx = torch.min(abs_x, dim=0)
    print(min_val)
    
    # import pdb;pdb.set_trace()
    return np.array([x[min_idx][0], y[min_idx][0], z_values[min_idx].numpy()])

def pixel_to_world_ray(K, pose_w2c, uv):
    """计算从相机中心经过像素点的射线方向"""
    u, v = uv
    K_inv = np.linalg.inv(K)
    dir_cam = K_inv @ np.array([u, v, 1.0])
    dir_cam = dir_cam / np.linalg.norm(dir_cam)

    R = pose_w2c[:3, :3]
    t = pose_w2c[:3, 3]
    c2w = np.eye(4)
    c2w[:3, :3] = R.T
    c2w[:3, 3] = -R.T @ t

    ray_dir = c2w[:3, :3] @ dir_cam
    cam_center = c2w[:3, 3]
    # import pdb;pdb.set_trace()
    print("cam_center: ", cam_center, "ray_dir: ", ray_dir)
    return cam_center, ray_dir

def raycast_dsm_intersection(cam_center, ray_dir, dsm, geotransform, num_samples=10000, return_pixels=False):
    """计算射线与DSM的交点"""
    # import pdb;pdb.set_trace()
    valid_mask = (dsm > 0) & (dsm < 10000)
    z_min = np.min(dsm[valid_mask])
    z_max = np.max(dsm[valid_mask])
    
    t_min = (z_min - cam_center[2]) / ray_dir[2]
    t_max = (z_max - cam_center[2]) / ray_dir[2]
    if t_min > t_max:
        t_min, t_max = t_max, t_min
    
    t_vals = np.linspace(t_min, t_max, num_samples)
    points = cam_center[None, :] + t_vals[:, None] * ray_dir[None, :]
    
    x_origin, x_pixel_size, y_origin, y_pixel_size = geotransform.c, geotransform.a, geotransform.f, geotransform.e
    cols = ((points[:, 0] - x_origin) / x_pixel_size).astype(int)
    rows = ((points[:, 1] - y_origin) / y_pixel_size).astype(int)
    
    valid_points = (rows >= 0) & (rows < dsm.shape[0]) & (cols >= 0) & (cols < dsm.shape[1])
    if not np.any(valid_points):
        return None
        
    rows = np.clip(rows, 0, dsm.shape[0]-1)
    cols = np.clip(cols, 0, dsm.shape[1]-1)
    
    sampled_heights = map_coordinates(dsm, [rows, cols], order=1)
    
    z_diff = np.abs(points[:, 2] - sampled_heights)
    idx = np.argmin(z_diff)
    
    world_point = points[idx]
    dsm_row = rows[idx]
    dsm_col = cols[idx]
    
    if return_pixels:
        # 返回世界坐标和DSM像素索引
        return world_point, dsm_row, dsm_col
    else:
        # 只返回世界坐标（兼容旧代码）
        return world_point

class RayLocalizer:
    def __init__(self, dsm, geotransform, pose, intrinsics, qname, fr_result, ref_img_path=None):
        self.pose = pose  # 查询相机位姿
        self.intrinsics = intrinsics  # 查询相机内参
        self.dsm, self.geotransform = dsm, geotransform
        self.points_2d = []
        self.points_3d = []
        self.dsm_pixels = []  # 存储DSM像素索引
        self.scale = 1.0
        self.f_txt = fr_result
        self.q_name = qname
        self.num_sample = 1000
        self.ref_img_path = ref_img_path
    
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            orig_x = int(x / self.scale)
            orig_y = int(y / self.scale)
            self.points_2d.append((orig_x, orig_y))
            # 使用DSM的最小高度作为目标高度来计算3D点
            cam_center, ray_dir = pixel_to_world_ray(self.intrinsics, self.pose, [x, y])
            world_point = raycast_dsm_intersection(cam_center, ray_dir, self.dsm, self.geotransform)
            print(world_point)
            rounded_world_point = np.round(world_point, 1)
            # 不再写入TXT格式，只保留JSON格式输出
            # self.f_txt.write(self.q_name + ' ' + ' '.join(map(str, rounded_world_point)) + '\n')
            # world_point = caculate_predictXYZ(self.intrinsics, self.pose, (x, y), self.geotransform, self.area, self.num_sample, self.area_minZ)
            # pixel_to_world(self.intrinsics, self.pose, (x, y), self.area_minZ)
            self.points_3d.append(world_point)
            # 在图像上绘制点和坐标
            cv2.circle(self.current_image, (x, y), 3, (0, 255, 0), -1)
            # text = f"2D:({x},{y}) 3D:({world_point[0]:.2f},{world_point[1]:.2f},{world_point[2]:.2f})"
            # cv2.putText(self.current_image, text, (x+5, y-5), 
            #            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow('Image', self.current_image)
            
            print(f"\n点击位置:")
            print(f"2D坐标: ({x}, {y})")
            print(f"3D坐标: ({world_point[0]:.2f}, {world_point[1]:.2f}, {world_point[2]:.2f})")
    
    def localize(self, img_path):
        self.current_image = cv2.imread(img_path)
        if self.current_image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        
        h, w = self.current_image.shape[:2]
        max_width, max_height = 800, 600
        self.scale = min(max_width / w, max_height / h, 1.0)

        # 缩放图像用于显示
        disp_w, disp_h = int(w * self.scale), int(h * self.scale)
        self.display_image = cv2.resize(self.current_image, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
            
        # 创建窗口并设置鼠标回调
        cv2.namedWindow('Image', cv2.WINDOW_NORMAL)
        cv2.setMouseCallback('Image', self.mouse_callback)
        
        print("\n使用说明:")
        print("- 左键点击图像选择点")
        print("- 按'c'清除所有点")
        print("- 按'q'退出程序")
        print("- 按's'保存当前点集")
        
        while True:
            cv2.imshow('Image', self.current_image)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                # 清除所有点
                self.current_image = cv2.imread(img_path)
                self.points_2d = []
                self.points_3d = []
                cv2.imshow('Image', self.current_image)
            elif key == ord('s'):
                # 保存点集
                if len(self.points_2d) > 0:
                    points_data = {
                        'points_2d': np.array(self.points_2d),
                        'points_3d': np.array(self.points_3d)
                    }
                    save_path = Path(img_path).parent / 'selected_points.npz'
                    np.savez(save_path, **points_data)
                    print(f"\n点集已保存到: {save_path}")
        
        cv2.destroyAllWindows()
        return np.array(self.points_2d), np.array(self.points_3d)

    def localize_from_json(self, query_points, img_path, save_path=None, rot_R=None):
        """
        用 JSON 中的像素点代替人工点击，完成射线追踪和三维坐标计算
        :param query_points: 查询点列表，格式：[{"id": "1", "pixel": [x, y]}, ...]
        :param img_path: 查询图像路径
        :param save_path: 结果保存路径前缀（可选）
        :param rot_R: 旋转矩阵（可选）
        :return: (points_2d, points_3d) 2D点和3D点列表
        """
        # 加载图像
        self.current_image = cv2.imread(img_path)
        if self.current_image is None:
            raise ValueError(f"无法读取图像: {img_path}")

        points_2d = []
        points_3d = []
        self.dsm_pixels = []  # 清空DSM像素索引列表
        
        print(f"开始自动射线追踪，处理 {len(query_points)} 个点...")
        
        for i, pt in enumerate(query_points):
            pid = pt["id"]
            x_orig, y_orig = pt["pixel"]
            
            print(f"处理点 {i+1}/{len(query_points)}: ID={pid}, 像素坐标=({x_orig}, {y_orig})")
            
            # 执行射线追踪
            try:
                cam_center, ray_dir = pixel_to_world_ray(self.intrinsics, self.pose, [x_orig, y_orig])
                result = raycast_dsm_intersection(cam_center, ray_dir, self.dsm, self.geotransform, return_pixels=True)
                
                if result is not None:
                    world_point, dsm_row, dsm_col = result
                    points_2d.append((x_orig, y_orig))
                    points_3d.append(world_point)
                    self.dsm_pixels.append((dsm_row, dsm_col))
                    
                    # # 在图像上绘制点
                    # cv2.circle(self.current_image, (int(x_orig), int(y_orig)), 5, (0, 255, 0), -1)
                    # # 添加点ID标签
                    # cv2.putText(self.current_image, f"{pid}", 
                    #           (int(x_orig) + 8, int(y_orig) - 8), 
                    #           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    # 不再写入TXT格式，只保留JSON格式输出
                    
                    print(f"  成功: 3D坐标=({world_point[0]:.2f}, {world_point[1]:.2f}, {world_point[2]:.2f})")
                else:
                    print(f"  失败: 射线追踪未找到交点")
                    
            except Exception as e:
                print(f"  错误: {e}")
                continue
        
        # 保存带标记点的图像
        if save_path:
            # 保存点集数据
            if len(points_2d) > 0:
                points_data = {
                    'points_2d': np.array(points_2d),
                    'points_3d': np.array(points_3d)
                }
                np.savez(save_path, **points_data)
                print(f"点集已保存到: {save_path}")
            

        print(f"射线追踪完成，成功处理 {len(points_2d)}/{len(query_points)} 个点")
        
        return np.array(points_2d), np.array(points_3d)

    def save_comparison_image(self, query_img_path, ref_img_path, points_2d, points_3d, save_path, rot_R=None):
        """
        保存左右对比图像：左边是查询图像上的标注点，右边是DOM图像上对应的世界坐标点
        """
        if len(points_2d) == 0:
            print("没有点数据，跳过对比图像保存")
            return
            
        # 加载查询图像和参考图像
        query_img = cv2.imread(query_img_path)
        ref_img = cv2.imread(ref_img_path)
        
        if query_img is None:
            print("无法加载查询图像")
            return
        if ref_img is None:
            print("无法加载参考图像")
            return
            
        # 创建左侧图像（查询图像 + 标注点）
        left_img = query_img.copy()
        for i, (x, y) in enumerate(points_2d):
            cv2.circle(left_img, (int(x), int(y)), 5, (0, 255, 0), -1)
            cv2.putText(left_img, f"{i+1}", (int(x) + 8, int(y) - 8), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # 创建右侧图像（DOM图像 + DSM像素索引对应的点）
        right_img = ref_img.copy()
        
        # 获取裁剪信息（从geotransform推断）
        # 假设裁剪是200m x 200m，对应400x400像素
        crop_size_m = 200.0  # 200米
        crop_size_pixels = 400  # 400像素
        pixel_size = crop_size_m / crop_size_pixels  # 每像素0.5米
        
        for i, (world_point, dsm_pixel) in enumerate(zip(points_3d, self.dsm_pixels)):
            # 将3D世界坐标转换为裁剪后的DOM像素坐标
            try:
                # 计算裁剪区域的偏移（需要从主代码获取，这里先用估算）
                # 从调试信息看，裁剪中心大约是 (399036, 3131207)
                crop_center_x = 399036.44
                crop_center_y = 3131207.67
                
                # 计算相对于裁剪中心的偏移
                offset_x = world_point[0] - crop_center_x
                offset_y = world_point[1] - crop_center_y
                
                # 转换为裁剪图像的像素坐标
                dom_col = int(offset_x / pixel_size + crop_size_pixels / 2)
                dom_row = int(offset_y / pixel_size + crop_size_pixels / 2)
                
            except Exception as e:
                # 如果转换失败，尝试直接使用DSM坐标的简单映射
                dom_col = dsm_pixel[1] % crop_size_pixels
                dom_row = dsm_pixel[0] % crop_size_pixels
            
            # 检查像素坐标是否在图像范围内
            if 0 <= dom_col < right_img.shape[1] and 0 <= dom_row < right_img.shape[0]:
                cv2.circle(right_img, (dom_col, dom_row), 5, (0, 0, 255), -1)
                cv2.putText(right_img, f"{i+1}", (dom_col + 8, dom_row - 8), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            else:
                print(f"点 {i+1} 的DOM像素坐标超出图像范围: ({dom_col}, {dom_row})")
        
        # 添加标题
        cv2.putText(left_img, "Query Points", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(right_img, "DOM World Points", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # 确保两个图像尺寸相同
        h, w = left_img.shape[:2]
        right_img = cv2.resize(right_img, (w, h))
        
        # 水平拼接图像
        comparison_img = np.hstack((left_img, right_img))
        
        # 保存对比图像
        comparison_save_path = save_path.replace('.npz', '_comparison.jpg')
        cv2.imwrite(comparison_save_path, comparison_img)
        print(f"对比图像已保存到: {comparison_save_path}")
    
    def world_to_dom_pixel(self, world_point):
        """
        将3D世界坐标直接转换为DOM图像上的像素坐标（使用geotransform）
        """
        try:
            # 使用geotransform将世界坐标转换为DOM像素坐标
            x_origin = self.geotransform.c
            y_origin = self.geotransform.f
            x_pixel_size = self.geotransform.a
            y_pixel_size = self.geotransform.e
            
            # 计算像素坐标
            col = int((world_point[0] - x_origin) / x_pixel_size)
            row = int((world_point[1] - y_origin) / y_pixel_size)
            
            return col, row
            
        except Exception as e:
            print(f"世界坐标转DOM像素坐标错误: {e}")
            return None

    def print_error(self, qname, points_3d, query_points, gt_dict, f_json):
        """
        points_3d: 射线追踪后的点坐标 (N, 3) - 包含xyz三维坐标
        query_points: pixel.json中该图片的点列表（含id）
        gt_dict: {idx(str): [x, y, z]}
        """
        for idx, pt in enumerate(query_points):
            pid = str(pt["id"])  # GT的ID
            # 提取当前估计坐标，空则填 NaN
            est_xyz = np.array([np.nan, np.nan, np.nan], dtype=float)
            if idx < len(points_3d):
                entry = points_3d[idx]
                try:
                    if isinstance(entry, np.ndarray):
                        if entry.ndim == 2 and entry.shape[0] >= 1 and entry.shape[1] >= 3:
                            est_xyz = entry[0, :3]
                        elif entry.ndim == 1 and entry.shape[0] >= 3:
                            est_xyz = entry[:3]
                except Exception:
                    pass

            # 计算距离（若 est_xyz 存在 NaN，则置为 None）
            if pid in gt_dict:
                gt_xyz = np.array(gt_dict[pid])
                if np.all(np.isfinite(est_xyz)):
                    distance = float(np.linalg.norm(est_xyz - gt_xyz))
                else:
                    distance = None
                record = {
                    "image_name": qname,
                    "gt_id": pid,
                    "est_xyz": [None if not np.isfinite(v) else float(v) for v in est_xyz],
                    "gt_xyz": gt_xyz.tolist(),
                    "distance": distance
                }
            else:
                record = {
                    "image_name": qname,
                    "gt_id": pid,
                    "est_xyz": [None if not np.isfinite(v) else float(v) for v in est_xyz],
                    "gt_xyz": None,
                    "distance": None
                }

            # 写入 JSON Lines，每条记录一行
            f_json.write(json.dumps(record, ensure_ascii=False) + "\n")
            f_json.flush()

            # print 输出和 JSON 内容一致
            import logging
            logger = logging.getLogger()
            logger.info(f"射线追踪结果 - 图像: {qname}, 点ID: {pid}, 估计坐标: {est_xyz}, 距离: {distance}")
            print(f"射线追踪结果 - 图像: {qname}, 点ID: {pid}, 估计坐标: {est_xyz}, 距离: {distance}")
            # print(json.dumps(record, ensure_ascii=False))

    def eval(self, q_pose, q_intrinsics, q_depth, qname, f_txt):

        q_points_3d, _ = get_3d_points(q_intrinsics, q_pose, q_depth, self.points_2d)
        for idx, dist in enumerate(range(q_points_3d.shape[0])):
            # print(q_points_3d.shape[0])
            distances_2d = np.linalg.norm(q_points_3d[idx, :2] - self.points_3d[idx][:2])
            # 不再写入TXT格式，只保留JSON格式输出
            # f_txt.write(f"{qname} {idx} {distances_2d:.6f}\n")
            print(f"Point pair {idx}: {distances_2d:.3f} meters (XY distance)")
            print(q_points_3d[idx, :2], self.points_3d[idx][:2])
        
        return q_points_3d
        