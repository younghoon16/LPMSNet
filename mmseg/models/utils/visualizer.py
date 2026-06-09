import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import os
import torch
import cv2
from sklearn.decomposition import PCA
from matplotlib.gridspec import GridSpec


def visualize(batch_img_metas, scale_mapsA, scale_mapsB, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    img_meta = batch_img_metas[0]
    img_path1 = img_meta['img_path']
    img_path2 = img_path1.replace('/A/', '/B/')
    seg_map_path = img_path1.replace('/A/', '/label/')
    fn = img_path1.split('/')[-1]

    # 多尺度可视化
    img_A = plot_multiscale_scores(scale_mapsA, img_path1, title="Original Image A")
    img_B = plot_multiscale_scores(scale_mapsB, img_path2, title="Original Image B")

    # 多尺度差异计算
    diff_maps = [torch.abs(a - b) for a, b in zip(scale_mapsA, scale_mapsB)]
    img_diff = plot_multiscale_diff(diff_maps, seg_map_path)

    # 拼接最终结果
    final_img = vertical_concat([img_A, img_B, img_diff], spacing=20)
    final_img.save(os.path.join(save_dir, fn))


def plot_multiscale_diff(diff_maps, seg_map_path):
    """
    横向排列的多尺度差异可视化
    Args:
        diff_maps: List[Tensor] - 各尺度差异图列表
        seg_map_path: str - 真值标签路径
    Returns:
        PIL.Image
    """
    num_scales = len(diff_maps)
    fig, axes = plt.subplots(1, num_scales + 1, figsize=(6 * (num_scales + 1), 5))  # 横向排列

    # 真值标签显示在最左侧
    label = plt.imread(seg_map_path)
    axes[0].imshow(label, cmap='gray')
    axes[0].set_title("Ground Truth", fontsize=12)
    axes[0].axis('off')

    # 各尺度差异图横向排列
    scales = ['64×64', '32×32', '16×16', '8×8'][:num_scales]  # 自适应尺度数量
    for i, (ax, diff, scale) in enumerate(zip(axes[1:], diff_maps, scales), start=1):
        data = diff[0].cpu().numpy().mean(0)
        im = ax.imshow(data, cmap='jet',
                       vmin=0, vmax=np.percentile(data, 99))
        ax.set_title(f"{scale} Scale\n(μ={data.mean():.2f})", fontsize=10)
        ax.axis('off')
        # plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    return fig_to_pil(fig)


def plot_multiscale_scores(scale_maps, img_path, title="Multi-scale Scores"):
    """横向排列的多尺度score_map可视化"""
    num_scales = len(scale_maps)
    fig, axes = plt.subplots(1, num_scales + 1, figsize=(6 * (num_scales + 1), 5))

    # 原始图像显示在最左侧
    img = plt.imread(img_path)
    axes[0].imshow(img)
    axes[0].set_title(title, fontsize=12)
    axes[0].axis('off')

    # 各尺度热力图横向排列
    scales = ['64×64', '32×32', '16×16', '8×8'][:num_scales]
    for i, (ax, scale_map, scale) in enumerate(zip(axes[1:], scale_maps, scales), start=1):
        data = scale_map[0].cpu().numpy().mean(0)
        ax.imshow(img, alpha=0.3)
        im = ax.imshow(data, cmap='jet', alpha=0.7,
                       vmin=np.percentile(data, 5),
                       vmax=np.percentile(data, 95))
        ax.set_title(f"{scale}", fontsize=10)
        ax.axis('off')
        # plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.suptitle(title, fontsize=14, y=1.05)
    plt.tight_layout()
    return fig_to_pil(fig)

def fig_to_pil(fig):
    """将matplotlib figure转为PIL图像"""
    fig.canvas.draw()
    img = Image.frombytes('RGB', fig.canvas.get_width_height(),
                         fig.canvas.tostring_rgb())
    plt.close()
    return img

def vertical_concat(images, spacing=10, bg_color=(255, 255, 255)):
    """
    垂直拼接多个PIL图像

    Args:
        images (list): PIL.Image对象列表
        spacing (int): 图像间距（像素）
        bg_color (tuple): 背景色(R,G,B)

    Returns:
        PIL.Image: 拼接结果
    """
    # 计算总高度（包含间距）
    widths, heights = zip(*(img.size for img in images))
    total_height = sum(heights) + spacing * (len(images) - 1)

    # 创建画布
    result = Image.new('RGB', (max(widths), total_height), bg_color)

    # 逐个粘贴图像
    y_offset = 0
    for img in images:
        result.paste(img, ((max(widths) - img.width) // 2, y_offset))
        y_offset += img.height + spacing

    return result


def process_feature_with_pca(feat, feat_name='', target_shape=None):
    """
    处理特征：e1使用PCA彩色可视化，其他使用通道平均

    Args:
        feat: 特征张量
        feat_name: 特征名称
        target_shape: 目标输出形状 (H, W)

    Returns:
        处理后的图像 [H, W, 3]
    """
    if torch.is_tensor(feat):
        feat = feat.detach().cpu()

    if feat.dim() == 4:  # [B, C, H, W]
        feat_np = feat[0].numpy()  # [C, H, W]
        C, H, W = feat_np.shape

        # 重塑为 [C, H*W] -> 转置为 [H*W, C]
        feat_2d = feat_np.reshape(C, H * W).T

        # 应用PCA
        n_components = min(3, C)
        if C > 1:
            try:
                pca = PCA(n_components=n_components, random_state=42)
                feat_pca = pca.fit_transform(feat_2d)  # [H*W, n_components]
                variance_ratio = pca.explained_variance_ratio_.sum()
                print(f"{feat_name}: PCA降维 (解释方差: {variance_ratio:.3f})")

                # 重塑为 [H, W, n_components]
                feat_3d = feat_pca.reshape(H, W, n_components)

                # 转换为RGB图像
                if n_components == 1:
                    # 单通道 -> 灰度转RGB
                    img_single = feat_3d.squeeze()
                    # 归一化
                    img_min, img_max = img_single.min(), img_single.max()
                    if img_max - img_min > 1e-6:
                        img_single = (img_single - img_min) / (img_max - img_min)
                    img_single = (img_single * 255).astype(np.uint8)
                    # 应用热力图
                    colored = cv2.applyColorMap(img_single, cv2.COLORMAP_PLASMA)
                    img_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

                elif n_components == 2:
                    # 双通道 -> 扩展到3通道
                    img_two = np.zeros((H, W, 3), dtype=np.float32)
                    img_two[:, :, :2] = feat_3d
                    # 对每个通道归一化
                    for c in range(3):
                        channel = img_two[:, :, c]
                        cmin, cmax = channel.min(), channel.max()
                        if cmax - cmin > 1e-6:
                            img_two[:, :, c] = (channel - cmin) / (cmax - cmin)
                    img_rgb = (img_two * 255).astype(np.uint8)

                else:  # n_components >= 3
                    # 三通道 -> 取前3个主成分
                    img_three = feat_3d[:, :, :3]
                    # 对每个通道归一化
                    for c in range(3):
                        channel = img_three[:, :, c]
                        cmin, cmax = channel.min(), channel.max()
                        if cmax - cmin > 1e-6:
                            img_three[:, :, c] = (channel - cmin) / (cmax - cmin)
                    img_rgb = (img_three * 255).astype(np.uint8)

                # 调整大小
                if target_shape and (H, W) != target_shape:
                    img_rgb = cv2.resize(img_rgb, (target_shape[1], target_shape[0]),
                                         interpolation=cv2.INTER_NEAREST)

                return img_rgb

            except Exception as e:
                print(f"{feat_name}: PCA失败, 使用通道平均 ({e})")
                # 降级到通道平均
                feat_vis = feat[0].mean(dim=0).numpy()
        else:
            feat_vis = feat[0, 0, :, :].numpy()

    # 对非e1特征或PCA失败的情况，继续原来的处理
    if 'img_rgb' not in locals():
        # 标准化处理
        feat_np = feat_vis if isinstance(feat_vis, np.ndarray) else feat_vis.numpy()

        # 归一化
        vmin, vmax = feat_np.min(), feat_np.max()
        if vmax - vmin > 1e-6:
            feat_np = (feat_np - vmin) / (vmax - vmin)
        feat_np = (feat_np * 255).astype(np.uint8)

        # 应用热力图
        if feat_name == 'e1':
            colored = cv2.applyColorMap(feat_np, cv2.COLORMAP_JET)
        else:
            colored = cv2.applyColorMap(feat_np, cv2.COLORMAP_PLASMA)

        img_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)

        # 调整大小
        if target_shape:
            H, W = feat_np.shape
            if (H, W) != target_shape:
                img_rgb = cv2.resize(img_rgb, (target_shape[1], target_shape[0]),
                                     interpolation=cv2.INTER_NEAREST)

    return img_rgb


def create_features_flow(batch_img_metas, features_dict, gap_size=10, save_path=None):
    """
    可视化所有特征（包含CLIP编码器特征）

    布局（5行×5列）：
    第1行：T1图像 | e4特征 | e3特征 | e2特征 | e1特征
    第2行：T2图像 | 标签   | d1特征 | d2特征 | d3特征
    第3行：xA[0]  | xA[1]  | xA[2]  | xA[3]  | (空白)
    第4行：xB[0]  | xB[1]  | xB[2]  | xB[3]  | (空白)
    第5行：|Δ0|   | |Δ1|   | |Δ2|   | |Δ3|   | (空白)

    其中 Δi = |xA[i] - xB[i]|
    """
    print(save_path)
    os.makedirs(save_path, exist_ok=True)

    # 获取图像路径
    img_meta = batch_img_metas[0]
    img_path1 = img_meta.get('img_path', '')
    img_path2 = img_path1.replace('/A/', '/B/')
    seg_map_path = img_path1.replace('/A/', '/label/')

    # 加载原始图像
    img1 = cv2.imread(img_path1)
    img2 = cv2.imread(img_path2)
    seg_map = cv2.imread(seg_map_path)

    if img1 is None or img2 is None:
        print("Warning: Could not load input images")
        return None

    img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
    img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    if seg_map is not None:
        seg_map = cv2.cvtColor(seg_map, cv2.COLOR_BGR2RGB)

    # 确定目标大小
    target_h, target_w = img1.shape[:2]

    # 准备所有图像行
    all_rows = []

    # === 第1行：T1 + 编码器特征 ===
    row1_images = []

    # T1图像
    row1_images.append(img1)

    # 编码器特征 e4, e3, e2, e1
    for feat_name in ['e4', 'e3', 'e2', 'e1']:
        if feat_name in features_dict:
            feat_img = process_feature_with_pca(features_dict[feat_name], feat_name, (target_h, target_w))
            row1_images.append(feat_img)
        else:
            # 占位空白
            row1_images.append(np.ones((target_h, target_w, 3), dtype=np.uint8) * 255)

    all_rows.append(row1_images)

    # === 第2行：T2 + Label + 解码器特征 ===
    row2_images = []

    # T2图像
    row2_images.append(img2)

    # 标签
    if seg_map is not None:
        seg_resized = cv2.resize(seg_map, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
        row2_images.append(seg_resized)
    else:
        row2_images.append(np.zeros((target_h, target_w, 3), dtype=np.uint8))

    # 解码器特征 d1, d2, d3
    for feat_name in ['d1', 'd2', 'd3']:
        if feat_name in features_dict:
            feat_img = process_feature_with_pca(features_dict[feat_name], feat_name, (target_h, target_w))
            row2_images.append(feat_img)
        else:
            row2_images.append(np.ones((target_h, target_w, 3), dtype=np.uint8) * 255)

    # 第2行只有4列，添加一个空白列凑齐5列
    if len(row2_images) < 5:
        row2_images.append(np.ones((target_h, target_w, 3), dtype=np.uint8) * 255)

    all_rows.append(row2_images)

    # === 创建画布 ===
    n_rows = len(all_rows)  # 应该是5
    n_cols = 5

    # 计算画布大小
    canvas_w = n_cols * target_w + (n_cols - 1) * gap_size
    canvas_h = n_rows * target_h + (n_rows - 1) * gap_size

    # 创建白色画布
    canvas = np.ones((canvas_h, canvas_w, 3), dtype=np.uint8) * 255

    # 放置所有图像
    for row_idx in range(n_rows):
        row_images = all_rows[row_idx]
        y_start = row_idx * (target_h + gap_size)
        y_end = y_start + target_h

        for col_idx in range(n_cols):
            x_start = col_idx * (target_w + gap_size)
            x_end = x_start + target_w

            if col_idx < len(row_images):
                canvas[y_start:y_end, x_start:x_end] = row_images[col_idx]

    # === 保存结果 ===
    if save_path and img_path1:
        fn = os.path.basename(img_path1)
        name_no_ext = os.path.splitext(fn)[0]
        save_file = os.path.join(save_path, f"{name_no_ext}.png")

        cv2.imwrite(save_file, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        print(f"Saved all features PCA layout to: {save_file}")

    return canvas


# 主函数
def visualize_features_flow(batch_img_metas, features_dict, figsize=None, save_path=None):
    """
    创建紧凑但有白色间隔的可视化

    布局：
    第一行：T1图像 | 白色间隔 | e4特征 | 白色间隔 | e3特征 | 白色间隔 | e2特征 | 白色间隔 | e1特征
    第二行：T2图像 | 白色间隔 | 标签   | 白色间隔 | d1特征 | 白色间隔 | d2特征 | 白色间隔 | d3特征

    白色背景，图像间有明显间隔
    """
    return create_features_flow(batch_img_metas, features_dict, gap_size=10, save_path=save_path)

