from matplotlib import pyplot as plt
import numpy as np
import matplotlib.cm as cm
from PIL import Image
import matplotlib
import cv2
matplotlib.use('Agg')  
from PIL import Image

Image.MAX_IMAGE_PIXELS = 500000000  # 设置到5亿像素

def plot_match_dji(ref_path, rot_path, q_path, matches, save_path, name, rot_R = None, percent=0.2):

    rot_ref_img = Image.open(rot_path)
    query_img = Image.open(q_path)
    ref_img = Image.open(ref_path) 

    num2plot = int(percent * len(matches))
    selected_indices = np.random.choice(len(matches), num2plot, replace=False)

    qmatches = np.column_stack((matches[:, 0], matches[:, 1]))
    rmatches = np.column_stack((matches[:, 2], matches[:, 3]))
    if rot_R is not None:
        ones_column = np.ones((rmatches.shape[0], 1))
        ref_pts2d_homo = np.hstack((rmatches, ones_column))
        ref_pts2d_homo = np.dot(np.linalg.inv(rot_R), ref_pts2d_homo.T)
        matches_ref_rot = (ref_pts2d_homo[:2, ] / ref_pts2d_homo[2,:]).T
    else:
        matches_ref_rot = rmatches
    
    
    query_selected = qmatches[selected_indices]
    new_selected = matches_ref_rot[selected_indices]
    map_selected = rmatches[selected_indices]
    
    Color = np.zeros(num2plot)
    col_max = np.max(query_selected, axis=0)
    x = query_selected[:,0]/col_max[0]
    y = query_selected[:,1]/col_max[1]
    Color = np.sqrt(x**2+y**2)
    
    # import pdb;pdb.set_trace()
    fig, axes = plt.subplots(1, 3, figsize=(12, 8), dpi=150)
    axes[0].imshow(rot_ref_img)
    axes[1].imshow(ref_img)
    axes[2].imshow(query_img)
     # 使用一次性调用scatter绘制所有点
    axes[2].scatter(query_selected[:, 0], query_selected[:, 1], c=Color, cmap=cm.hsv,s=4)
    axes[1].scatter(new_selected[:, 0], new_selected[:, 1], c=Color, cmap=cm.hsv,s=4)
    axes[0].scatter(map_selected[:, 0], map_selected[:, 1], c=Color, cmap=cm.hsv, s=4)

    # 隐藏坐标轴
    for ax in axes:
        ax.axis('off')
    
    # 调整布局
    plt.tight_layout()

    write_path = save_path + '/' + name + '.jpg'
    plt.savefig(str(write_path), bbox_inches='tight', pad_inches=0)
    plt.close()

    return matches_ref_rot


def plot_match(q_path, rot_path, ref_path, matches, save_path, name, rot_R = None, percent=0.2):

    query_img = Image.open(rot_path)
    map_img = Image.open(ref_path)
    ori_img = Image.open(q_path)
    # import pdb;pdb.set_trace()

    num2plot = int(percent * len(matches))
    selected_indices = np.random.choice(len(matches), num2plot, replace=False)

    qmatches = np.column_stack((matches[:, 0], matches[:, 1]))
    rmatches = np.column_stack((matches[:, 2], matches[:, 3]))
    if rot_R is not None:
        ones_column = np.ones((qmatches.shape[0], 1))
        query_pts2d_homo = np.hstack((qmatches, ones_column))
        query_pts2d_homo = np.dot(np.linalg.inv(rot_R), query_pts2d_homo.T)
        matches_query_rot = (query_pts2d_homo[:2, ] / query_pts2d_homo[2,:]).T
    else:
        matches_query_rot = qmatches
    
    query_selected = qmatches[selected_indices]
    new_selected = matches_query_rot[selected_indices]
    map_selected = rmatches[selected_indices]
    
    Color = np.zeros(num2plot)
    col_max = np.max(query_selected, axis=0)
    x = query_selected[:,0]/col_max[0]
    y = query_selected[:,1]/col_max[1]
    Color = np.sqrt(x**2+y**2)
    
    # import pdb;pdb.set_trace()
    fig, axes = plt.subplots(1, 2, figsize=(8, 8), dpi=150)
    axes[0].imshow(query_img)
    # axes[1].imshow(ori_img)
    axes[1].imshow(map_img)
     # 使用一次性调用scatter绘制所有点
    axes[0].scatter(query_selected[:, 0], query_selected[:, 1], c=Color, cmap=cm.hsv,s=4)
    # axes[1].scatter(new_selected[:, 0], new_selected[:, 1], c=Color, cmap=cm.hsv,s=4)
    axes[1].scatter(map_selected[:, 0], map_selected[:, 1], c=Color, cmap=cm.hsv, s=4)

    # 隐藏坐标轴
    for ax in axes:
        ax.axis('off')
    
    # 调整布局
    plt.tight_layout()

    write_path = save_path + '/' + name + '.jpg'
    plt.savefig(str(write_path), bbox_inches='tight', pad_inches=0)
    plt.close()


def plot_match_2view(q_path, r_path, matches, save_path, percent=0.2):

    ori_img = Image.open(q_path)
    ref_img = Image.open(r_path)
    
    # ori_img = q_path.squeeze(0).permute(1, 2, 0).cpu().numpy()
    # ref_img = r_path.squeeze(0).permute(1, 2, 0).cpu().numpy()
    # ori_img =q_path
    # ref_img = r_path

    num2plot = int(percent * len(matches))
    selected_indices = np.random.choice(len(matches), num2plot, replace=False)
    
    query_selected = matches[selected_indices]
    new_selected = matches[selected_indices]
    
    Color = np.zeros(num2plot)
    col_max = np.max(query_selected, axis=0)
    x = query_selected[:,0]/col_max[0]
    y = query_selected[:,1]/col_max[1]
    Color = np.sqrt(x**2+y**2)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 8), dpi=150)
    axes[0].imshow(ori_img)
    axes[1].imshow(ref_img)
     # 使用一次性调用scatter绘制所有点
    axes[0].scatter(query_selected[:, 0], query_selected[:, 1], c=Color, cmap=cm.hsv,s=4)
    axes[1].scatter(new_selected[:, 2], new_selected[:, 3], c=Color, cmap=cm.hsv,s=4)

    # 隐藏坐标轴
    for ax in axes:
        ax.axis('off')
    
    # 调整布局
    plt.tight_layout()
    plt.savefig(str(save_path), bbox_inches='tight', pad_inches=0)
    plt.close()


def manual_match(q_path, r_path, save_path):
    import os

    query_img = cv2.imread(q_path)  # 读取查询图像
    ref_img = cv2.imread(r_path)    # 读取参考图像
    disp_w, disp_h = 1000, 1000  # 显示尺寸限制

    def resize_with_scale(img, max_w, max_h):
        h, w = img.shape[:2]
        scale = min(max_w / w, max_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return resized, scale

    img1_disp, scale1 = resize_with_scale(query_img, disp_w, disp_h)
    img2_disp, scale2 = resize_with_scale(ref_img, disp_w, disp_h)

    img1_original = img1_disp.copy()
    img2_original = img2_disp.copy()

    query_points = []
    reference_points = []

    phase = {'current': 'query'}  # 控制当前是点Query还是Reference

    def on_mouse_query(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and phase['current'] == 'query':
            x_orig = int(x / scale1)
            y_orig = int(y / scale1)
            query_points.append((x_orig, y_orig))
            print(f"Query point {len(query_points)}: ({x_orig}, {y_orig})")
            redraw()

    def on_mouse_reference(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and phase['current'] == 'reference':
            x_orig = int(x / scale2)
            y_orig = int(y / scale2)
            reference_points.append((x_orig, y_orig))
            print(f"Reference point {len(reference_points)}: ({x_orig}, {y_orig})")
            redraw()

    def redraw():
        img1_disp[:] = img1_original.copy()
        img2_disp[:] = img2_original.copy()
        for idx, pt in enumerate(query_points):
            pt_disp = (int(pt[0] * scale1), int(pt[1] * scale1))
            cv2.circle(img1_disp, pt_disp, 5, (255, 0, 0), -1)
            cv2.putText(img1_disp, str(idx+1), (pt_disp[0]+5, pt_disp[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 1)
        for idx, pt in enumerate(reference_points):
            pt_disp = (int(pt[0] * scale2), int(pt[1] * scale2))
            cv2.circle(img2_disp, pt_disp, 5, (0, 0, 255), -1)
            cv2.putText(img2_disp, str(idx+1), (pt_disp[0]+5, pt_disp[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 1)

    cv2.namedWindow('Query Image')
    cv2.namedWindow('Reference Image')
    cv2.setMouseCallback('Query Image', on_mouse_query)
    cv2.setMouseCallback('Reference Image', on_mouse_reference)

    print("Phase 1: Click points on Query Image.")
    print("When done, press 'n' to switch to Reference Image point selection.")
    print("Then click corresponding points on Reference Image, press 'q' to finish.")

    while True:
        cv2.imshow('Query Image', img1_disp)
        cv2.imshow('Reference Image', img2_disp)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('n') and phase['current'] == 'query':
            print("Switched to Reference point selection.")
            phase['current'] = 'reference'
        elif key == ord('q') and phase['current'] == 'reference':
            break

    cv2.destroyAllWindows()

    if len(query_points) != len(reference_points):
        print(f"Error: Query points = {len(query_points)}, Reference points = {len(reference_points)}. Numbers must match!")
        return None

    matches = []
    for q_pt, r_pt in zip(query_points, reference_points):
        matches.append([q_pt[0], q_pt[1], r_pt[0], r_pt[1]])
    matches = np.array(matches)

    print(f"Collected {len(matches)} ordered manual matches.")

    # ===================== 保存打点图 ======================
    os.makedirs(save_path, exist_ok=True)
    # 保存Query图
    q_save_path = os.path.join(save_path, 'query_marked.jpg')
    full_q_img = query_img.copy()
    for idx, pt in enumerate(query_points):
        cv2.circle(full_q_img, pt, 10, (255, 0, 0), -1)
        cv2.putText(full_q_img, str(idx+1), (pt[0]+10, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,0,0), 2)
    cv2.imwrite(q_save_path, full_q_img)

    # 保存Reference图
    r_save_path = os.path.join(save_path, 'reference_marked.jpg')
    full_r_img = ref_img.copy()
    for idx, pt in enumerate(reference_points):
        cv2.circle(full_r_img, pt, 10, (0, 0, 255), -1)
        cv2.putText(full_r_img, str(idx+1), (pt[0]+10, pt[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
    cv2.imwrite(r_save_path, full_r_img)

    print(f"Saved marked images to {save_path}")

    return matches



def plot_match_2viewtest(q_path, r_path, matches, save_path, percent=0.5):
    import numpy as np
    import matplotlib.pyplot as plt
    from PIL import Image
    from matplotlib import cm
    from skimage.measure import ransac
    from skimage.transform import FundamentalMatrixTransform
    from matplotlib.collections import LineCollection
    # 加载图像并获取尺寸
    ori_img = Image.open(q_path)
    ref_img = Image.open(r_path)
    # 获取图像尺寸
    w1, h1 = ori_img.size
    w2, h2 = ref_img.size

    # 拼接两张图像
    combined_img = Image.new('RGB', (w1 + w2, max(h1, h2)))  # 创建拼接后的图像
    combined_img.paste(ori_img, (0, 0))  # 左侧放置查询图像
    combined_img.paste(ref_img, (w1, 0))  # 右侧放置参考图像

    # 准备匹配点数据
    matches1 = np.column_stack((matches[:, 0], matches[:, 1]))
    matches2 = np.column_stack((matches[:, 2], matches[:, 3]))

    # 随机选择指定比例的匹配点
    num2plot = int(percent * len(matches1))
    selected_indices = np.random.choice(len(matches1), num2plot, replace=False)
    query_selected = matches1[selected_indices]
    ref_selected = matches2[selected_indices]

    # RANSAC处理
    inliers = None
    if len(query_selected) > 8:
        try:
            model, inliers = ransac(
                data=(query_selected, ref_selected),
                model_class=FundamentalMatrixTransform,
                min_samples=8,
                residual_threshold=1,
                max_trials=2000
            )
            inlier_count = np.sum(inliers)
        except Exception as e:
            print(f"RANSAC error: {e}")
            inliers = np.ones(len(query_selected), dtype=bool)

    # 可视化拼接图像和连线
    fig, ax = plt.subplots(figsize=(15, 8))
    ax.imshow(combined_img)
    ax.axis("off")  # 关闭坐标轴

    # 绘制内点连线
    for i, (q_pt, r_pt) in enumerate(zip(query_selected, ref_selected)):
        if inliers[i]:  # 只绘制内点
            color = 'g'  # 内点连线为绿色
            ax.plot(
                [q_pt[0], r_pt[0] + w1],  # x 坐标：左图点到右图点
                [q_pt[1], r_pt[1]],       # y 坐标：左图点到右图点
                color=color, alpha=0.6, linewidth=1
            )
    text = f"Inliers: {inlier_count}"
    ax.text(10, 10, text, color='white', fontsize=12, bbox=dict(facecolor='black', alpha=0.5))
    # 保存可视化后的图像
    plt.savefig(str(save_path), bbox_inches='tight', pad_inches=0, dpi=150)

