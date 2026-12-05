"""
配置管理模块
负责处理实验配置的加载、更新和路径模板格式化
"""

import os
import yaml
from typing import Dict, Any, List, Tuple, Optional


class ConfigManager:
    """配置管理器类"""
    
    def __init__(self, config_path: str):
        """
        初始化配置管理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            raise Exception(f"无法加载配置文件 {self.config_path}: {str(e)}")
    
    def format_path_template(self, template: str, **kwargs) -> str:
        """
        格式化路径模板
        
        Args:
            template: 路径模板字符串
            **kwargs: 模板变量
            
        Returns:
            格式化后的路径
        """
        try:
            return template.format(**kwargs)
        except KeyError as e:
            raise Exception(f"路径模板缺少变量 {e}: {template}")
    
    def update_config_for_experiment(self, method: str, modality: str, scene: str, map_type: Optional[str] = None) -> Dict[str, Any]:
        """
        根据实验参数更新配置
        
        Args:
            method: 匹配方法
            modality: 数据类型
            scene: 场景
            map_type: 地图类型（可选）
            
        Returns:
            更新后的配置字典
        """
        # 复制原始配置
        current_config = self.config.copy()
        current_config['method'] = method
        current_config['map_type'] = map_type
        
        # 更新query路径
        current_config['query']['query_path'] = self.format_path_template(
            self.config['query']['query_path_template'], scene=scene, modality=modality
        )
        current_config['query']['query_txt_path'] = self.format_path_template(
            self.config['query']['query_txt_path_template'], scene=scene, modality=modality
        )
        current_config['query']['pixel_json_path'] = self.format_path_template(
            self.config['query']['pixel_json_path_template'], scene=scene, modality=modality
        )
        # GT_path 不需要格式化，直接使用
        current_config['query']['GT_path'] = self.config['query']['GT_path']
        
        # 更新ref路径
        current_config['ref']['ref_path'] = self.format_path_template(
            self.config['ref']['ref_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
        )
        current_config['ref']['ref_rgb_path'] = self.format_path_template(
            self.config['ref']['ref_rgb_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
        )
        current_config['ref']['ref_depth_path'] = self.format_path_template(
            self.config['ref']['ref_depth_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
        )
        current_config['ref']['ref_npy_path'] = self.format_path_template(
            self.config['ref']['ref_npy_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
        )
        
        # 更新result路径
        current_config['result']['match_save_path'] = self.format_path_template(
            self.config['result']['match_save_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
        )

        if 'homography_save_path_template' in self.config['result']:
            current_config['result']['homography_save_path'] = self.format_path_template(
                self.config['result']['homography_save_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
            )
        if 'homography_json_template' in self.config['result']:
            current_config['result']['homography_json'] = self.format_path_template(
                self.config['result']['homography_json_template'], scene=scene, modality=modality, method=method, map_type=map_type
            )
        if 'ray_trace_save_path_template' in self.config['result']:
            current_config['result']['ray_trace_save_path'] = self.format_path_template(
                self.config['result']['ray_trace_save_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
            )
        if 'ray_trace_json_template' in self.config['result']:
            current_config['result']['ray_trace_json'] = self.format_path_template(
                self.config['result']['ray_trace_json_template'], scene=scene, modality=modality, method=method, map_type=map_type
            )
        
        # 更新rot路径
        current_config['rot']['rot_save_path'] = self.format_path_template(
            self.config['rot']['rot_save_path_template'], scene=scene, modality=modality, method=method, map_type=map_type
        )
        
        # 根据map_type和scene获取对应的DSM/DOM路径
        if map_type and 'map' in self.config and map_type in self.config['map']:
            if scene in self.config['map'][map_type]:
                map_config = self.config['map'][map_type][scene]
                current_config['ref']['ref_DSM_path'] = map_config['ref_DSM_path']
                current_config['ref']['ref_DOM_path'] = map_config['ref_DOM_path']
                print(f"使用地图路径: DSM={map_config['ref_DSM_path']}, DOM={map_config['ref_DOM_path']}")
            else:
                print(f"警告: 未找到scene '{scene}' 在map_type '{map_type}' 中的配置，使用默认路径")
        else:
            print(f"警告: 未找到map_type '{map_type}' 的配置，使用默认路径")
        
        return current_config
    
    def get_experiment_configs(self) -> List[Tuple[str, str, str, Optional[str]]]:
        """
        获取所有实验配置
        
        Returns:
            实验配置列表，每个元素为 (method, modality, scene, map_type)
        """
        # 从配置文件读取可选项
        modalities = self.config.get('selected_modalities', self.config.get('modalities', []))
        methods = self.config.get('selected_methods', self.config.get('methods', []))
        scenes = self.config.get('selected_scenes', self.config.get('scenes', []))
        
        # 处理map_types，支持单个值或列表
        selected_map_types = self.config.get('selected_map_types', None)
        selected_map_type = self.config.get('selected_map_type', None)
        available_map_types = self.config.get('map_types', ['sat'])
        
        if selected_map_types is not None:
            map_types = selected_map_types
        elif selected_map_type is not None:
            if isinstance(selected_map_type, str):
                map_types = [selected_map_type]
            else:
                map_types = selected_map_type
        else:
            map_types = available_map_types
        
        # 生成实验配置
        experiment_configs = []
        for map_type in map_types:
            for method in methods:
                for modality in modalities:
                    for scene in scenes:
                        experiment_configs.append((method, modality, scene, map_type))
        
        return experiment_configs
    
    def check_experiment_availability(self, method: str, modality: str, scene: str, map_type: Optional[str] = None) -> Tuple[bool, List[str]]:
        """
        检查实验所需的输入文件是否存在
        
        Args:
            method: 匹配方法
            modality: 数据类型
            scene: 场景
            map_type: 地图类型（可选）
            
        Returns:
            (是否可用, 缺失文件列表)
        """
        missing_files = []
        
        # 检查query相关文件
        query_path = self.format_path_template(
            self.config['query']['query_path_template'], scene=scene, modality=modality
        )
        query_txt_path = self.format_path_template(
            self.config['query']['query_txt_path_template'], scene=scene, modality=modality
        )
        pixel_json_path = self.format_path_template(
            self.config['query']['pixel_json_path_template'], scene=scene, modality=modality
        )
        gt_path = self.config['query']['GT_path']
        
        if not os.path.isdir(query_path):
            missing_files.append(f"query_path: {query_path}")
        if not os.path.isfile(query_txt_path):
            missing_files.append(f"subs_all: {query_txt_path}")
        if not os.path.isfile(pixel_json_path):
            missing_files.append(f"pixel.json: {pixel_json_path}")
        if not (gt_path and os.path.isfile(gt_path)):
            missing_files.append(f"GT.json: {gt_path}")
        
        return len(missing_files) == 0, missing_files
    
    def get_debug_path(self, scene: str, modality: str, method: str, map_type: Optional[str] = None) -> str:
        """
        获取debug路径
        
        Args:
            scene: 场景
            modality: 数据类型
            method: 匹配方法
            map_type: 地图类型（可选）
            
        Returns:
            格式化的debug路径
        """
        debug_path = self.config.get('debug_path', 'output/debug_crop_visualization')
        return self.format_path_template(debug_path, scene=scene, modality=modality, method=method, map_type=map_type)
    
    def get_original_config(self) -> Dict[str, Any]:
        """获取原始配置"""
        return self.config
    
    @staticmethod
    def load_selected_images(txt_path: str = "selected_images.txt") -> List[Dict[str, str]]:
        """
        从 selected_images.txt 读取图像列表
        
        Args:
            txt_path: txt文件路径
            
        Returns:
            图像字典列表，每个字典包含 img_path, scene, img_name, rel_alt, gb_pitch, gb_yaw
        """
        images = []
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if len(lines) < 2:
                    return images
                
                # 跳过表头
                for line in lines[1:]:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split('\t')
                    if len(parts) < 6:
                        continue
                    images.append({
                        'img_path': parts[0],
                        'scene': parts[1],
                        'img_name': parts[2],
                        'rel_alt': parts[3],
                        'gb_pitch': parts[4],
                        'gb_yaw': parts[5]
                    })
        except Exception as e:
            print(f"警告: 无法读取 {txt_path}: {str(e)}")
        return images
    
    @staticmethod
    def load_images_from_select_folder(select_folder: str = "select") -> Dict[str, List[Dict[str, str]]]:
        """
        从 select/ 文件夹加载每个场景的图像列表
        支持两种格式：
        1. 完整格式：img_path	scene	img_name	rel_alt	gb_pitch	gb_yaw	group_id
        2. 仅路径格式：每行一个图像路径
        
        Args:
            select_folder: select文件夹路径
            
        Returns:
            按场景分组的图像字典 {scene_name: [img_dicts]}
        """
        scene_images = {}
        
        # 检查 select 文件夹是否存在
        if not os.path.exists(select_folder):
            print(f"警告: {select_folder} 文件夹不存在")
            return scene_images
        
        # 查找所有 scene*.txt 文件
        import glob
        import re
        txt_files = glob.glob(os.path.join(select_folder, "scene*.txt"))
        
        for txt_file in txt_files:
            # 从文件名提取场景名（例如 scene1.txt -> scene1）
            scene_name = os.path.basename(txt_file).replace('.txt', '')
            
            images = []
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    if len(lines) < 2:
                        continue
                    
                    # 检查第一行，判断文件格式
                    first_line = lines[0].strip()
                    # 如果第一行是"img_path"或"path"（可能后面有tab），或者第一行不包含tab，则为仅路径格式
                    first_line_lower = first_line.lower().split('\t')[0]
                    is_path_only = first_line_lower in ['img_path', 'path'] or '\t' not in first_line
                    
                    # 跳过表头
                    for line in lines[1:]:
                        line = line.strip()
                        if not line:
                            continue
                        
                        if is_path_only:
                            # 格式2：仅路径格式
                            img_path = line.strip()
                            if not img_path:
                                continue
                            
                            # 从路径中提取img_name和scene
                            # 路径格式：dji_dataset/data/scene2/thermal/img/20250814_112219293.jpg
                            img_name = os.path.basename(img_path).replace('.jpg', '').replace('.JPG', '')
                            
                            # 从路径中提取scene（例如：scene2, scene1_ther）
                            scene_match = re.search(r'scene\d+(_\w+)?', img_path)
                            if scene_match:
                                extracted_scene = scene_match.group(0)
                            else:
                                # 如果路径中没有scene信息，使用文件名中的场景名
                                extracted_scene = scene_name
                            
                            images.append({
                                'img_path': img_path,
                                'scene': extracted_scene,
                                'img_name': img_name,
                                'rel_alt': '',  # 仅路径格式没有这些信息
                                'gb_pitch': '',
                                'gb_yaw': ''
                            })
                        else:
                            # 格式1：完整格式（原有格式）
                            parts = line.split('\t')
                            if len(parts) < 6:
                                continue
                            images.append({
                                'img_path': parts[0],
                                'scene': parts[1],
                                'img_name': parts[2],
                                'rel_alt': parts[3],
                                'gb_pitch': parts[4],
                                'gb_yaw': parts[5]
                            })
            except Exception as e:
                print(f"警告: 无法读取 {txt_file}: {str(e)}")
            
            if images:
                scene_images[scene_name] = images
        
        return scene_images
    

    @staticmethod
    def load_images_from_select_folder_rgb(select_folder: str = "select") -> Dict[str, List[Dict[str, str]]]:
        """
        从 select/ 文件夹加载每个场景的图像列表
        
        Args:
            select_folder: select文件夹路径
            
        Returns:
            按场景分组的图像字典 {scene_name: [img_dicts]}
        """
        scene_images = {}
        
        # 检查 select 文件夹是否存在
        if not os.path.exists(select_folder):
            print(f"警告: {select_folder} 文件夹不存在")
            return scene_images
        
        # 查找所有 scene*.txt 文件
        import glob
        txt_files = glob.glob(os.path.join(select_folder, "scene*.txt"))
        
        for txt_file in txt_files:
            # 从文件名提取场景名（例如 scene1.txt -> scene1）
            scene_name = os.path.basename(txt_file).replace('.txt', '')
            
            images = []
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    if len(lines) < 2:
                        continue
                    
                    # 跳过表头
                    for line in lines[1:]:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split('\t')
                        if len(parts) < 6:
                            continue
                        images.append({
                            'img_path': parts[0],
                            'scene': parts[1],
                            'img_name': parts[2],
                            'rel_alt': parts[3],
                            'gb_pitch': parts[4],
                            'gb_yaw': parts[5]
                        })
            except Exception as e:
                print(f"警告: 无法读取 {txt_file}: {str(e)}")
            
            if images:
                scene_images[scene_name] = images
        
        return scene_images
    


    @staticmethod
    def filter_images_by_scene_modality(images: List[Dict[str, str]], scene: str, modality: str) -> List[Dict[str, str]]:
        """
        根据场景和模态过滤图像
        
        Args:
            images: 图像字典列表
            scene: 场景名称
            modality: 模态类型（rgb 或 thermal）
            
        Returns:
            过滤后的图像列表
        """
        filtered = []
        for img in images:
            if img['scene'] == scene:
                # 从 img_path 中提取模态信息
                if modality in img['img_path'].lower():
                    filtered.append(img)
        return filtered

    @staticmethod
    def load_images_from_select_folder_new(select_folder: str = "select") -> Dict[str, List[Dict[str, str]]]:
        """
        从 select/ 文件夹加载每个场景的图像列表（支持新的命名规则）
        
        新的命名规则: scene1_rgb.txt, scene1_thermal.txt, scene1_ther_rgb.txt, scene8_foggy_rgb.txt 等
        文件名格式: {scene}_{modality}.txt
        其中 scene 可以是 scene1, scene1_ther, scene8_foggy 等（foggy/night 等是场景名的一部分）
        modality 只能是 rgb 或 thermal（只有这两种模态）
        
        示例:
            - scene1_rgb.txt -> 场景: scene1, 模态: rgb
            - scene1_thermal.txt -> 场景: scene1, 模态: thermal
            - scene1_ther_rgb.txt -> 场景: scene1_ther, 模态: rgb
            - scene8_foggy_rgb.txt -> 场景: scene8_foggy, 模态: rgb
        
        Args:
            select_folder: select文件夹路径
            
        Returns:
            按场景分组的图像字典 {scene_name: [img_dicts]}
            相同场景的所有模态图像会被合并
        """
        scene_images = {}
        
        # 检查 select 文件夹是否存在
        if not os.path.exists(select_folder):
            print(f"警告: {select_folder} 文件夹不存在")
            return scene_images
        
        # 已知的模态后缀（只有 rgb 和 thermal 是模态，foggy/night 等是场景名的一部分）
        known_modalities = ['rgb', 'thermal']
        
        # 查找所有 scene*.txt 文件（包括 scene1_rgb.txt 等）
        import glob
        txt_files = glob.glob(os.path.join(select_folder, "scene*.txt"))
        
        for txt_file in txt_files:
            # 从文件名提取场景名和模态名
            # 例如: scene1_rgb.txt -> scene: scene1, modality: rgb
            #      scene1_ther_thermal.txt -> scene: scene1_ther, modality: thermal
            #      scene8_foggy_rgb.txt -> scene: scene8_foggy, modality: rgb
            basename = os.path.basename(txt_file).replace('.txt', '')
            
            # 尝试从文件名中提取场景名（去掉模态后缀）
            # 只识别 rgb 和 thermal 作为模态后缀，foggy/night 等是场景名的一部分
            scene_name = None
            for mod in known_modalities:
                if basename.endswith('_' + mod):
                    # 找到模态后缀，提取场景名
                    scene_name = basename[:-len('_' + mod)]
                    break
            
            # 如果没有找到已知的模态后缀，使用整个文件名作为场景名（兼容旧格式）
            if scene_name is None:
                scene_name = basename
            
            images = []
            try:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                    if len(lines) < 2:
                        continue
                    
                    # 检查是否有 group_id 列（新的格式）
                    header = lines[0].strip().split('\t')
                    has_group_id = 'group_id' in header
                    
                    # 跳过表头
                    for line in lines[1:]:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split('\t')
                        if len(parts) < 6:
                            continue
                        
                        img_dict = {
                            'img_path': parts[0],
                            'scene': parts[1],
                            'img_name': parts[2],
                            'rel_alt': parts[3],
                            'gb_pitch': parts[4],
                            'gb_yaw': parts[5]
                        }
                        
                        # 如果有 group_id 列，添加它
                        if has_group_id and len(parts) >= 7:
                            img_dict['group_id'] = parts[6]
                        
                        images.append(img_dict)
            except Exception as e:
                print(f"警告: 无法读取 {txt_file}: {str(e)}")
            
            # 合并到场景图像字典中
            if images:
                if scene_name not in scene_images:
                    scene_images[scene_name] = []
                scene_images[scene_name].extend(images)
        
        return scene_images

