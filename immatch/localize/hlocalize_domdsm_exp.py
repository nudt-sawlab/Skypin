
import torch
import numpy as np
import pycolmap
import cv2
import os
from scipy.ndimage import map_coordinates
import json
os.environ["OPENCV_IO_ENABLE_OPENEXR"]="1"
from immatch.localize.target_localize import get_3d_points

def qvec2rotmat(qvec):
    return np.array([
        [1 - 2 * qvec[2]**2 - 2 * qvec[3]**2,
         2 * qvec[1] * qvec[2] - 2 * qvec[0] * qvec[3],
         2 * qvec[3] * qvec[1] + 2 * qvec[0] * qvec[2]],
        [2 * qvec[1] * qvec[2] + 2 * qvec[0] * qvec[3],
         1 - 2 * qvec[1]**2 - 2 * qvec[3]**2,
         2 * qvec[2] * qvec[3] - 2 * qvec[0] * qvec[1]],
        [2 * qvec[3] * qvec[1] - 2 * qvec[0] * qvec[2],
         2 * qvec[2] * qvec[3] + 2 * qvec[0] * qvec[1],
         1 - 2 * qvec[1]**2 - 2 * qvec[2]**2]])

class HSLocalizer:
    def __init__(self, matches,  npy_path=None):

        self.matches_q = matches[:, :2]
        self.matches_r = matches[:, 2:]
        # self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if npy_path is not None:
            height_map = np.load(npy_path)[:,:, 2]
            coords = np.stack([self.matches_r[:, 1], self.matches_r[:, 0]])  # shape: (2, N)
            heights = map_coordinates(height_map, coords, order=1, mode='nearest')  # shape: (N,)
            
            valid0 = (heights > 0) & (heights < 10000) & np.isfinite(heights)
            if valid0.any():
                mean_height = np.mean(heights[valid0])
                # mean_height = np.median(heights[valid0])
                print("mean_height",mean_height)
                valid_mask = valid0 & (heights <= mean_height)  # 或 mean_height
                valid_points = self.matches_r[valid_mask]
                if len(valid_points) > 10:
                    print("更新匹配点")
                    self.matches_r = valid_points
                    self.matches_q = self.matches_q[valid_mask]
            
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu'), torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    

    def map_coordinates_cuda(self, height_map, coords, order=1, mode='nearest'):
        """CUDA版本的map_coordinates"""
        # 将数据移到GPU
        print("device",self.device[0])
        height_map_gpu = torch.tensor(height_map, device=self.device[0])
        coords_gpu = torch.tensor(coords, device=self.device[0])
        
        # 使用torch.nn.functional.grid_sample
        h, w = height_map_gpu.shape
        coords_normalized = torch.zeros_like(coords_gpu, dtype=torch.float32)
        coords_normalized[0] = 2.0 * coords_gpu[0] / (w - 1) - 1.0
        coords_normalized[1] = 2.0 * coords_gpu[1] / (h - 1) - 1.0
        
        grid = coords_normalized.unsqueeze(1).unsqueeze(1)
        height_map_reshaped = height_map_gpu.unsqueeze(0).unsqueeze(0)
        
        result = torch.nn.functional.grid_sample(
            height_map_reshaped, grid, mode='bilinear', 
            padding_mode='border', align_corners=True
        )
        
        return result.squeeze().cpu().numpy()




    def main_localize_warp_fig(self, q_img_path, r_img_path, save_path):
        if self.matches_q is None or self.matches_r is None or len(self.matches_q) < 4 or len(self.matches_r) < 4 :
            return None

        try:
            H_q2r, mask = cv2.findHomography(self.matches_q, self.matches_r, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            
            # 检查 H_q2r 是否有效
            if H_q2r is None or np.allclose(H_q2r, 0) or not np.isfinite(H_q2r).all():
                return None
                
        except Exception as e:
            print(f"findHomography 失败: {e}")
            return None

        q_img = cv2.imread(q_img_path)
        r_img = cv2.imread(r_img_path)

        if q_img is None or r_img is None:
            return None

        try:
            # 先对Query图做warp
            warped_q_img = cv2.warpPerspective(q_img, H_q2r, (r_img.shape[1], r_img.shape[0]))

            # 将warp后的Query图和Reference图叠加 (alpha blending)
            alpha = 0.6  # 融合透明度，0.5表示各占一半
            overlay_img = cv2.addWeighted(warped_q_img, alpha, r_img, 1 - alpha, 0)

            if save_path is not None:
                cv2.imwrite(save_path, overlay_img)

            return H_q2r
        except Exception as e:
            print(f"warpPerspective 失败: {e}")
            return None


    def main_localize_warp(self, q_img_path, r_img_path, save_path):
        """
        计算homography矩阵，不包含可视化操作（图像读取、warp变换等）
        用于时间测量，确保只测量核心定位算法的时间
        """
        if self.matches_q is None or self.matches_r is None or len(self.matches_q) < 4 or len(self.matches_r) < 4 :
            return None

        try:
            H_q2r, mask = cv2.findHomography(self.matches_q, self.matches_r, method=cv2.RANSAC, ransacReprojThreshold=3.0)
            
            # 检查 H_q2r 是否有效
            if H_q2r is None or np.allclose(H_q2r, 0) or not np.isfinite(H_q2r).all():
                return None
                
            return H_q2r
                
        except Exception as e:
            print(f"findHomography 失败: {e}")
            return None

    def main_localize(self, q_img_path, r_img_path, save_path):

        H_q2r, mask = cv2.findHomography(self.matches_q, self.matches_r, method=cv2.RANSAC, ransacReprojThreshold=3.0)

        q_img = cv2.imread(q_img_path)
        r_img = cv2.imread(r_img_path)
        warped_img1 = cv2.warpPerspective(q_img, H_q2r, (r_img.shape[1], r_img.shape[0]))
        if save_path is not None:
            cv2.imwrite(save_path, warped_img1)
        
        return H_q2r
    
    # def interactive_point_mapping(self, q_img_path, r_img_path, H_q2r, r_dsm_path, save_path):
    
    #     # 加载图像（原始尺寸）
    #     img1 = cv2.imread(r_img_path)  # 左图（目标图）
    #     img2 = cv2.imread(q_img_path)  # 右图（查询图）

    #     if img1 is None or img2 is None:
    #         raise ValueError("图像读取失败")

    #     # 设置显示缩放大小
    #     disp_w, disp_h = 1200, 600

    #     def resize_with_scale(img, max_w, max_h):
    #         h, w = img.shape[:2]
    #         scale = min(max_w / w, max_h / h, 1.0)
    #         resized = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    #         return resized, scale

    #     # 分别缩放显示图像
    #     img1_disp, scale1 = resize_with_scale(img1, disp_w, disp_h)
    #     img2_disp, scale2 = resize_with_scale(img2, disp_w, disp_h)

    #     clicked_right_pts = []
    #     mapped_left_pts = []
    #     compute_3d = []

    #     def on_mouse(event, x, y, flags, param):
    #         nonlocal img1_disp, img2_disp

    #         if event == cv2.EVENT_LBUTTONDOWN:
    #             # 将显示图坐标映射回原图
    #             x_orig = int(x / scale2)
    #             y_orig = int(y / scale2)
    #             pt_right = np.array([[x_orig, y_orig]], dtype=np.float32)  # shape: (1, 2)
    #             pt_right_h = cv2.convertPointsToHomogeneous(pt_right).reshape(3, 1)

    #             # 单应矩阵映射到左图
    #             pt_left_h = H_q2r @ pt_right_h
    #             pt_left_h /= pt_left_h[2]
    #             x_left, y_left = int(pt_left_h[0]), int(pt_left_h[1])

    #             # 保存原图坐标
    #             clicked_right_pts.append((x_orig, y_orig))
    #             mapped_left_pts.append((x_left, y_left))
                

    #             # import pdb;pdb.set_trace()
    #             r_points_3d, _, _ = self.interpolate_depth(r_dsm_path, torch.tensor(np.array([[x_left,y_left]])))
    #             compute_3d.append(r_points_3d[:2])
    #             # 重新画图（在缩小图上画点）
    #             img1_disp = cv2.resize(img1.copy(), (img1_disp.shape[1], img1_disp.shape[0]), interpolation=cv2.INTER_AREA)
    #             img2_disp = cv2.resize(img2.copy(), (img2_disp.shape[1], img2_disp.shape[0]), interpolation=cv2.INTER_AREA)
    #             for index, (pr, pl) in enumerate(zip(clicked_right_pts, mapped_left_pts)):
    #                 # 缩放原图坐标到显示图坐标
    #                 pr_disp = (int(pr[0] * scale2), int(pr[1] * scale2))
    #                 pl_disp = (int(pl[0] * scale1), int(pl[1] * scale1))
    #                 cv2.circle(img2_disp, pr_disp, 5, (0, 0, 255), -1)
    #                 cv2.circle(img1_disp, pl_disp, 5, (255, 0, 0), -1)
    #                 cv2.putText(img1_disp, str(int(compute_3d[index][0][0])) + ' ' + str(int(compute_3d[index][0][1])), (pl_disp[0]-10, pl_disp[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color=(0,0,0), thickness=1)
            

    #     # 注册回调
    #     cv2.namedWindow('UAV Query Image', cv2.WINDOW_NORMAL)
    #     cv2.setMouseCallback('UAV Query Image', on_mouse)

    #     while True:
    #         cv2.imshow('DOM', img1_disp)
    #         cv2.imshow('UAV Query Image', img2_disp)
    #         key = cv2.waitKey(10) & 0xFF
    #         if key == ord('q'):
    #             break

    #     cv2.destroyAllWindows()

    #     # 原图副本
    #     img1_marked = img1.copy()
    #     img2_marked = img2.copy()

    #     # import pdb;pdb.set_trace()
    #     # 在左图上画映射点（蓝色）
    #     for idx, pt in enumerate(mapped_left_pts):
    #         cv2.circle(img1_marked, pt, int(img1_marked.shape[1]*0.01), (255, 0, 0), -1)
    #         cv2.putText(img1_marked, str(idx + 1), (pt[0] + 5, pt[1] - 5),
    #                     cv2.FONT_HERSHEY_SIMPLEX, int(img1_marked.shape[1]*0.01), (255, 0, 0), 1)
    #         cv2.putText(img1_marked, str(compute_3d[idx][:2]), (pt[0] + 20, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 5, (0,0,0), 1)

    #     # 在右图上画点击点（红色）
    #     for idx, pt in enumerate(clicked_right_pts):
    #         cv2.circle(img2_marked, pt, 5, (0, 0, 255), -1)
    #         cv2.putText(img2_marked, str(idx + 1), (pt[0] + 5, pt[1] - 5),
    #                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    #     save_path_left = save_path + 'left.jpg'
    #     save_path_right = save_path + 'right.jpg'
    #     # 分别保存两个图像
    #     cv2.imwrite(save_path_left, img1_marked)
    #     cv2.imwrite(save_path_right, img2_marked)

    #     return np.array(clicked_right_pts), np.array(mapped_left_pts)

    def mapping_from_json(self, query_points, q_img_path, r_img_path, H_q2r, r_dsm_path, save_path):
        """
        用 JSON 中的像素点代替人工点击，完成点的映射和三维坐标计算
        :param pixel_dict: {图片名: [点列表]} 的字典 (由 load_pixel_point 读取)
        :param q_img_path: 查询图像路径 (右图)
        :param r_img_path: 目标图像路径 (左图)
        :param H_q2r: 单应矩阵 (右 -> 左)
        :param r_dsm_path: DSM 路径
        :param save_path: 结果保存路径前缀
        """

        # 加载图像
        img1 = cv2.imread(r_img_path)  # 左图reference图
        img2 = cv2.imread(q_img_path)  # 右图query图

        if img1 is None or img2 is None:
            raise ValueError("图像读取失败")

        q_pts = []
        r_pts = []
        point_3d = []

        for pt in query_points:
            pid = pt["id"]
            x_orig, y_orig = pt["pixel"]

            # 转换为齐次坐标
            pt_right = np.array([[x_orig, y_orig]], dtype=np.float32)
            pt_right_h = cv2.convertPointsToHomogeneous(pt_right).reshape(3, 1)

            # 映射到左图
            pt_left_h = H_q2r @ pt_right_h
            pt_left_h /= pt_left_h[2]
            x_left, y_left = int(pt_left_h[0]), int(pt_left_h[1])

            q_pts.append((x_orig, y_orig))
            r_pts.append((x_left, y_left))

            # DSM 插值 (二维/三维坐标)
            r_points_3d, _, _ = self.interpolate_depth_cuda(
                r_dsm_path, torch.tensor(np.array([[x_left, y_left]]))
            )
            
            # r_points_3d = self.direct_index(
            #     r_dsm_path, torch.tensor(np.array([[x_left, y_left]]))
            # )
            point_3d.append(r_points_3d)  # 存 XY

        #     # 在图像上画点（可选）
        #     cv2.circle(img2, (int(x_orig), int(y_orig)), 5, (0, 0, 255), -1)
        #     cv2.putText(img2, str(pid), (int(x_orig)+5, int(y_orig)-5),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        #     cv2.circle(img1, (x_left, y_left), 5, (255, 0, 0), -1)
        #     cv2.putText(img1, str(pid), (x_left+5, y_left-5),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

        # # 保存结果图
        # save_path_left = save_path + '_left.jpg'
        # save_path_right = save_path + '_right.jpg'
        # cv2.imwrite(save_path_left, img1)
        # cv2.imwrite(save_path_right, img2)

        for i, pt in enumerate(point_3d):
            print(i, pt, len(pt) if isinstance(pt, (list, np.ndarray)) else "NA")


        return np.array(q_pts), np.array(r_pts), point_3d


    def direct_index(self, dsm_path, pos):
        world_points = np.load(dsm_path)
        
        # 处理torch张量
        if torch.is_tensor(pos):
            pos = pos.cpu().numpy()
        
        # 正确的索引方式
        if pos.ndim == 2:  # 如果是 [[x, y]] 形状
            i, j = int(pos[0, 1]), int(pos[0, 0])  # y, x
        else:  # 如果是 [x, y] 形状
            i, j = int(pos[1]), int(pos[0])  # y, x
        
        return world_points[i, j]

    
    def interpolate_depth(self, dsm_path, pos):

        world_points = torch.tensor(np.load(dsm_path))
        # import pdb;pdb.set_trace()
        ids = torch.arange(0, pos.shape[0])
        
        h, w, _ = world_points.shape
        # 像素坐标 (x, y) 分别对应列和行
        # depth是 H，W
        j = pos[:, 0] # W
        i = pos[:, 1] # H

        # 
        i_top_left = torch.clamp(torch.floor(i).long(), 0, h - 1)
        j_top_left = torch.clamp(torch.floor(j).long(), 0, w - 1)
        
        i_top_right = torch.clamp(torch.floor(i).long(), 0, h - 1)
        j_top_right = torch.clamp(torch.ceil(j).long(), 0, w - 1)
        
        i_bottom_left = torch.clamp(torch.ceil(i).long(), 0, h - 1)
        j_bottom_left = torch.clamp(torch.floor(j).long(), 0, w - 1)
        
        i_bottom_right = torch.clamp(torch.ceil(i).long(), 0, h - 1)
        j_bottom_right = torch.clamp(torch.ceil(j).long(), 0, w - 1)
        
        # 
        valid_top_left = torch.min(i_top_left >= 0, j_top_left >= 0)
        valid_top_right = torch.min(i_top_right >= 0, j_top_right < w)
        valid_bottom_left = torch.min(i_bottom_left < h, j_bottom_left >= 0)
        valid_bottom_right = torch.min(i_bottom_right < h, j_bottom_right < w)
        
        valid_corners = torch.min(
            torch.min(valid_top_left, valid_top_right),
            torch.min(valid_bottom_left, valid_bottom_right)
        )
        
        #
        i_top_left = i_top_left[valid_corners]
        j_top_left = j_top_left[valid_corners]
        i_top_right = i_top_right[valid_corners]
        j_top_right = j_top_right[valid_corners]
        i_bottom_left = i_bottom_left[valid_corners]
        j_bottom_left = j_bottom_left[valid_corners]
        i_bottom_right = i_bottom_right[valid_corners]
        j_bottom_right = j_bottom_right[valid_corners]
        
        # 
        valid_depth = torch.ones_like(valid_corners, dtype=torch.bool)
        for c in range(3):
            channel_valid = torch.min(
                torch.min(
                    world_points[i_top_left, j_top_left, c] > 0,
                    world_points[i_top_right, j_top_right, c] > 0
                ),
                torch.min(
                    world_points[i_bottom_left, j_bottom_left, c] > 0,
                    world_points[i_bottom_right, j_bottom_right, c] > 0
                )
            )
            valid_depth = torch.min(valid_depth, channel_valid)
        
        # 
        i_top_left = i_top_left[valid_depth]
        j_top_left = j_top_left[valid_depth]
        i_top_right = i_top_right[valid_depth]
        j_top_right = j_top_right[valid_depth]
        i_bottom_left = i_bottom_left[valid_depth]
        j_bottom_left = j_bottom_left[valid_depth]
        i_bottom_right = i_bottom_right[valid_depth]
        j_bottom_right = j_bottom_right[valid_depth]
        
        ids = ids.to(valid_depth.device)
        ids = ids[valid_depth]
        
        i = i[ids]
        j = j[ids]
        
        # 
        dist_i_top_left = i - i_top_left.double()
        dist_j_top_left = j - j_top_left.double()
        w_top_left = (1 - dist_i_top_left) * (1 - dist_j_top_left)
        w_top_right = (1 - dist_i_top_left) * dist_j_top_left
        w_bottom_left = dist_i_top_left * (1 - dist_j_top_left)
        w_bottom_right = dist_i_top_left * dist_j_top_left
       
        interpolated_depths = []
        for c in range(3):
            interpolated_depth = (
                w_top_left * world_points[i_top_left, j_top_left, c] +
                w_top_right * world_points[i_top_right, j_top_right, c] +
                w_bottom_left * world_points[i_bottom_left, j_bottom_left, c] +
                w_bottom_right * world_points[i_bottom_right, j_bottom_right, c]
            )
            interpolated_depths.append(interpolated_depth)
        
        # 
        interpolated_depth = torch.stack(interpolated_depths, dim=-1)
        
        pos = torch.cat([i.view(1, -1), j.view(1, -1)], dim=0)
        
        return interpolated_depth.numpy(), pos, ids.numpy()
    
    def interpolate_depth_cuda(self, dsm_path, pos):
        """
        检查相邻格点的有效性，并在 DSM 坐标网格中进行双线性插值。
        """
        # 1. 数据预处理
        if not hasattr(self, 'world_points_gpu') or self.world_points_gpu is None:
            world_points = np.load(dsm_path)
            self.world_points_gpu = torch.tensor(world_points, device=self.device[0])
        
        if not torch.is_tensor(pos):
            pos = torch.tensor(pos, device=self.device[0])
        elif pos.device != self.device[0]:
            pos = pos.to(self.device[0])
        
        h, w, _ = self.world_points_gpu.shape
        ids = torch.arange(0, pos.shape[0], device=self.device[0])
        
        # 2. 检查相邻 DSM 格点
        j, i = pos[:, 0], pos[:, 1]  # W, H
        
        # 边界检查
        i_top_left = torch.clamp(torch.floor(i).long(), 0, h - 1)
        j_top_left = torch.clamp(torch.floor(j).long(), 0, w - 1)
        i_top_right = torch.clamp(torch.floor(i).long(), 0, h - 1)
        j_top_right = torch.clamp(torch.ceil(j).long(), 0, w - 1)
        i_bottom_left = torch.clamp(torch.ceil(i).long(), 0, h - 1)
        j_bottom_left = torch.clamp(torch.floor(j).long(), 0, w - 1)
        i_bottom_right = torch.clamp(torch.ceil(i).long(), 0, h - 1)
        j_bottom_right = torch.clamp(torch.ceil(j).long(), 0, w - 1)
        
        # 角点有效性检查
        valid_top_left = torch.min(i_top_left >= 0, j_top_left >= 0)
        valid_top_right = torch.min(i_top_right >= 0, j_top_right < w)
        valid_bottom_left = torch.min(i_bottom_left < h, j_bottom_left >= 0)
        valid_bottom_right = torch.min(i_bottom_right < h, j_bottom_right < w)
        
        valid_corners = torch.min(
            torch.min(valid_top_left, valid_top_right),
            torch.min(valid_bottom_left, valid_bottom_right)
        )
        
        if not torch.any(valid_corners):
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, dtype=bool)
        
        # 3. 过滤有效角点
        i_top_left = i_top_left[valid_corners]
        j_top_left = j_top_left[valid_corners]
        i_top_right = i_top_right[valid_corners]
        j_top_right = j_top_right[valid_corners]
        i_bottom_left = i_bottom_left[valid_corners]
        j_bottom_left = j_bottom_left[valid_corners]
        i_bottom_right = i_bottom_right[valid_corners]
        j_bottom_right = j_bottom_right[valid_corners]
        
        # 4. 深度有效性检查
        valid_depth = torch.ones_like(valid_corners, dtype=torch.bool)
        for c in range(3):
            channel_valid = torch.min(
                torch.min(
                    self.world_points_gpu[i_top_left, j_top_left, c] > 0,
                    self.world_points_gpu[i_top_right, j_top_right, c] > 0
                ),
                torch.min(
                    self.world_points_gpu[i_bottom_left, j_bottom_left, c] > 0,
                    self.world_points_gpu[i_bottom_right, j_bottom_right, c] > 0
                )
            )
            valid_depth = torch.min(valid_depth, channel_valid)
        
        if not torch.any(valid_depth):
            return np.zeros((0, 3)), np.zeros((0, 2)), np.zeros(0, dtype=bool)
        
        # 5. 最终过滤
        i_top_left = i_top_left[valid_depth]
        j_top_left = j_top_left[valid_depth]
        i_top_right = i_top_right[valid_depth]
        j_top_right = j_top_right[valid_depth]
        i_bottom_left = i_bottom_left[valid_depth]
        j_bottom_left = j_bottom_left[valid_depth]
        i_bottom_right = i_bottom_right[valid_depth]
        j_bottom_right = j_bottom_right[valid_depth]
        
        ids = ids.to(valid_depth.device)
        ids = ids[valid_corners][valid_depth]
        
        i = i[valid_corners][valid_depth]
        j = j[valid_corners][valid_depth]
        
        # 6. 双线性插值
        dist_i = i - i_top_left.float()
        dist_j = j - j_top_left.float()
        
        w_top_left = (1 - dist_i) * (1 - dist_j)
        w_top_right = (1 - dist_i) * dist_j
        w_bottom_left = dist_i * (1 - dist_j)
        w_bottom_right = dist_i * dist_j
        
        # 7. 批量插值计算（避免循环）
        weights = torch.stack([w_top_left, w_top_right, w_bottom_left, w_bottom_right], dim=1)  # [N, 4]
        
        corners = torch.stack([
            self.world_points_gpu[i_top_left, j_top_left],      # top-left
            self.world_points_gpu[i_top_right, j_top_right],    # top-right
            self.world_points_gpu[i_bottom_left, j_bottom_left], # bottom-left
            self.world_points_gpu[i_bottom_right, j_bottom_right] # bottom-right
        ], dim=1)  # [N, 4, 3]
        
        # 批量插值
        weights_expanded = weights.unsqueeze(-1)  # [N, 4, 1]
        interpolated_depth = torch.sum(corners * weights_expanded, dim=1)  # [N, 3]
        
        # 8. 构建返回格式
        pos_return = torch.cat([j.view(1, -1), i.view(1, -1)], dim=0)
        
        # 9. 构建完整的valid_mask
        final_valid_mask = torch.zeros_like(valid_corners)
        final_valid_mask[valid_corners] = valid_depth
        
        return interpolated_depth.cpu().numpy(), pos_return.cpu().numpy(), final_valid_mask.cpu().numpy()



    def print(self, qname, r_points, r_dsm_path, f_txt):
        r_points_3d, _, _ = self.interpolate_depth(r_dsm_path, torch.tensor(r_points))
        for idx, dist in enumerate(range(r_points_3d.shape[0])):
            print(f"{qname} {str(idx)} {str(r_points_3d[idx, :2])}\n")
            f_txt.write(f"{qname} {str(idx)} {str(r_points_3d[idx, :2])}\n")


    def print_error(self, qname, points_3d, query_points, gt_dict, f_json, hq=False):
        """
        points_3d: 映射后的点坐标 (N, 3) - 包含xyz三维坐标
        query_points: pixel.json中该图片的点列表（含id）
        gt_dict: {idx(str): [x, y, z]}
        """
        for idx, pt in enumerate(query_points):
            pid = str(pt["id"])  # GT的ID
            # 提取当前估计坐标，空则填 NaN
            est_xyz = np.array([np.nan, np.nan, np.nan], dtype=float)
            if hq:
                est_xyz = np.array([np.nan, np.nan, np.nan], dtype=float)
            else:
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
            logger.info(f"单应性定位结果 - 图像: {qname}, 点ID: {pid}, 估计坐标: {est_xyz}, 距离: {distance}")
            print(json.dumps(record, ensure_ascii=False))

    def eval_points(self, qk, qp, qdepth, q_points, r_points, r_dsm_path, qname, f_txt):

        # q_points_3d, _ = get_3d_points(qk, qp, qdepth, q_points)
        r_points_3d, _, _ = self.interpolate_depth(r_dsm_path, torch.tensor(r_points))

        # import pdb;pdb.set_trace()
        for idx, dist in enumerate(range(r_points_3d.shape[0])):
            # print(q_points_3d.shape[0])
            # distances_2d = np.linalg.norm(q_points_3d[idx, :2] - r_points_3d[idx, :2])
            # f_txt.write(f"{qname} {idx} {distances_2d:.6f}\n")
            print(r_points_3d[idx, :2])
            f_txt.write(f"{qname} {idx} {r_points_3d[idx, :2]}\n")
            # print(f"Point pair {idx}: {distances_2d:.3f} meters (XY distance)")

        return r_points_3d
        