#!/usr/bin/env python3
"""
山地检测模块
基于DSM数据特征判断是否为山地地形
"""

import numpy as np

# 全局变量存储山地检测结果
GLOBAL_MOUNTAIN_DETECTION_RESULT = None

def set_global_mountain_result(result):
    """设置全局山地检测结果"""
    global GLOBAL_MOUNTAIN_DETECTION_RESULT
    GLOBAL_MOUNTAIN_DETECTION_RESULT = result

def get_global_mountain_result():
    """获取全局山地检测结果"""
    global GLOBAL_MOUNTAIN_DETECTION_RESULT
    return GLOBAL_MOUNTAIN_DETECTION_RESULT

def is_mountain_terrain():
    """检查当前是否为山地地形"""
    global GLOBAL_MOUNTAIN_DETECTION_RESULT
    if GLOBAL_MOUNTAIN_DETECTION_RESULT is None:
        return False
    return GLOBAL_MOUNTAIN_DETECTION_RESULT.get('is_mountain', False)

def get_terrain_type():
    """获取地形类型"""
    global GLOBAL_MOUNTAIN_DETECTION_RESULT
    if GLOBAL_MOUNTAIN_DETECTION_RESULT is None:
        return 'unknown'
    return GLOBAL_MOUNTAIN_DETECTION_RESULT.get('terrain_type', 'unknown')

def detect_mountain_terrain(dsm_data, valid_mask=None, threshold_config=None):
    """
    检测山地地形的函数
    
    Args:
        dsm_data: DSM高程数据 (numpy array)
        valid_mask: 有效数据掩码，如果为None则自动创建
        threshold_config: 阈值配置字典
    
    Returns:
        dict: 包含山地检测结果的字典
    """
    if threshold_config is None:
        # 默认阈值配置
        threshold_config = {
            'elevation_std_min': 15,      # 最小标准差（米）
            'elevation_skewness_min': 0.2, # 最小偏度
        }
    
    # 如果没有提供有效掩码，创建默认掩码
    if valid_mask is None:
        valid_mask = (dsm_data > 0) & (dsm_data < 10000)
    
    # 获取有效高程数据
    valid_elevation = dsm_data[valid_mask]
    
    if len(valid_elevation) == 0:
        return {
            'is_mountain': False,
            'elevation_std': 0,
            'elevation_skewness': 0,
            'terrain_type': 'plain',
            'reason': 'no_valid_data'
        }
    
    # 计算地形特征
    elevation_std = np.std(valid_elevation)
    elevation_mean = np.mean(valid_elevation)
    elevation_median = np.median(valid_elevation)
    elevation_skewness = (elevation_mean - elevation_median) / elevation_std if elevation_std > 0 else 0
    
    # 山地特征判断：偏度 + 标准差
    is_mountain = (
        elevation_skewness >= threshold_config['elevation_skewness_min'] and
        elevation_std >= threshold_config['elevation_std_min']
    )
    
    # 判断原因
    reason = []
    if elevation_skewness < threshold_config['elevation_skewness_min']:
        reason.append(f"偏度不足({elevation_skewness:.3f}<{threshold_config['elevation_skewness_min']})")
    if elevation_std < threshold_config['elevation_std_min']:
        reason.append(f"标准差不足({elevation_std:.1f}<{threshold_config['elevation_std_min']})")
    
    if not reason:
        reason = ["满足山地特征"]
    
    result = {
        'is_mountain': is_mountain,
        'elevation_std': elevation_std,
        'elevation_skewness': elevation_skewness,
        'elevation_mean': elevation_mean,
        'elevation_median': elevation_median,
        'terrain_type': 'mountain' if is_mountain else 'plain',
        'reason': '; '.join(reason)
    }
    
    # 自动设置全局变量
    set_global_mountain_result(result)
    
    return result


def get_mountain_detection_config():
    """
    获取山地检测的默认配置
    
    Returns:
        dict: 默认阈值配置
    """
    return {
        'elevation_std_min': 15,      # 最小标准差（米）
        'elevation_skewness_min': 0.2, # 最小偏度
    }


def print_mountain_detection_result(scene_name, result):
    """
    打印山地检测结果
    
    Args:
        scene_name: 场景名称
        result: 检测结果字典
    """
    status = "山地" if result['is_mountain'] else "平原"
    print(f"[{scene_name}] 地形检测: {status}")
    print(f"  标准差: {result['elevation_std']:.1f}m")
    print(f"  偏度: {result['elevation_skewness']:.3f}")
    print(f"  原因: {result['reason']}")


# 测试函数
def test_mountain_detection():
    """测试山地检测功能"""
    print("测试山地检测功能...")
    
    # 模拟山地数据（正偏度，适中标准差）
    mountain_data = np.random.normal(50, 18, 1000)  # 均值50，标准差18
    mountain_data = np.abs(mountain_data)  # 确保为正值
    
    # 模拟平原数据（低偏度，低标准差）
    plain_data = np.random.normal(30, 8, 1000)  # 均值30，标准差8
    plain_data = np.abs(plain_data)  # 确保为正值
    
    # 测试山地数据
    mountain_result = detect_mountain_terrain(mountain_data)
    print_mountain_detection_result("测试山地", mountain_result)
    
    # 测试平原数据
    plain_result = detect_mountain_terrain(plain_data)
    print_mountain_detection_result("测试平原", plain_result)


if __name__ == "__main__":
    test_mountain_detection()
