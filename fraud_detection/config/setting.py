#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
配置文件 - 通用聚类系统配置
"""
import os
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

@dataclass
class SystemConfig:
    RANDOM_STATE: int = 42
    PRIMARY_GPU_ID: int = 0
    MAX_WORKERS: int = 8
    GPU_MIN_FREE_MEMORY_GB: float = 2.0
    PROCESS_POOL_TIMEOUT: int = 600
        # --- 新增并行优化配置 ---
    # 并行策略: "compete" (所有GPU竞争同一个任务) 或 "divide_and_conquer" (每个GPU负责不同策略)
    PARALLEL_STRATEGY: str = "divide_and_conquer" 
    # Optuna用于多GPU同步的数据库地址
    OPTUNA_DB_URL: str = "sqlite:///optuna_study.db"
    # 每个GPU上并行运行的Optuna worker数量
    N_JOBS_PER_GPU: int = 1

@dataclass
class DataConfig:
    ID_COLUMN: str = "order_no"
    LABEL_COLUMN: str = "label"
    TIME_COLUMN: str = "申请时间"
    FACE_EMBEDDING_COLUMN: str = 'gpu_embedding_df_only'
    # UMAP降维参数
    ENABLE_UMAP_REDUCTION: bool = True
    UMAP_N_COMPONENTS: int = 32  # 降维后的维度
    UMAP_N_NEIGHBORS: int = 16

@dataclass
class FeatureEngineeringConfig:
        # --- 新增：KS值预筛选 ---
    ENABLE_KS_FILTER: bool = True  # 是否启用KS值预筛选
    KS_FILTER_THRESHOLD: float = 0.03  # KS值筛选的阈值
    # --- 有监督预筛选 ---
    ENABLE_SUPERVISED_PRE_SELECTION: bool = True
    # --- 核心修改：从固定数量改为比例 ---
    SUPERVISED_PRE_SELECTION_RATIO: float = 0.7  # 选择前30%最重要的特征
    # 新增：剔除高缺失率特征的阈值
    HIGH_MISSING_THRESHOLD: float = 0.3
    INITIAL_SELECTION_RATIO: float = 0.40  # 粗筛选阶段保留的重要性前20%的特征
    STEPWISE_MAX_FEATURES: int = 32      # 逐步回归阶段的最大特征数
    # XGBoost特征选择参数
    XGB_LAMBDA: float = 1.5
    XGB_ALPHA: float = 0.5
    XGB_CV_FOLDS: int = 5
    XGB_CV_ROUNDS: int = 100
    ADAPTIVE_IMPORTANCE_THRESHOLD: float = 0.90
    TOP_FEATURES_RATIO: float = 0.30
    ENABLE_IMPORTANCE_AVERAGING: bool = True
    IMPORTANCE_AVG_ITERATIONS: int = 3
    ENABLE_PCA_REDUCTION: bool = True               # 是否启用PCA对筛选后的特征进行降维
    DYNAMIC_PCA_COMPONENTS: bool = True             # 是否动态确定PCA维度数
    PCA_EXPLAINED_VARIANCE_TARGET: float = 0.90     # 动态选择时，目标方差解释比
    PCA_N_COMPONENTS: int = 16                      # 如果不使用动态选择，则使用此固定维度
@dataclass
class ClusteringConfig:
    # 通用聚类参数
    MAX_CLUSTER_COUNT: int = 200  # 全局最大簇数量约束
    MIN_CLUSTER_SIZE: int = 500
    
    # 优化参数
    OPTIMIZATION_TRIALS: int = 600 # 优化轮数
    OPTIMIZATION_TIMEOUT: int = 3600

@dataclass
class EvaluationConfig:
    RISK_CLUSTER_THRESHOLD: float = 0.18  # 定义风险簇的逾期率阈值
    STABILITY_DECAY_TOLERANCE: float = 0.8  # 验证集逾期率衰减容忍度

@dataclass
class PathsConfig:
    OUTPUT_DIR: str = "./output"
    CACHE_DIR: str = "./cache"
    LOG_DIR: str = "./logs"
    MODEL_VERSION: str = "multi_clustering_v1"
    
    # 数据文件路径
    TRAIN_CSV_PATH: str = "/home/risk/Shuxiang/data/df_20wTr.csv"
    TEST_CSV_PATH: str = "/home/risk/Shuxiang/data/df_NEW.csv"
    
    def get_model_path(self, algorithm_name: str) -> str:
        """获取特定算法的模型保存路径"""
        return os.path.join(self.OUTPUT_DIR, f"{algorithm_name}_{self.MODEL_VERSION}.pkl")
    
    def get_result_path(self, algorithm_name: str) -> str:
        """获取特定算法的结果保存路径"""
        return os.path.join(self.OUTPUT_DIR, f"{algorithm_name}_predictions_{self.MODEL_VERSION}.csv")

class EnhancedConfig:
    """增强配置类"""
    
    def __init__(self):
        self.system = SystemConfig()
        self.data = DataConfig()
        self.feature_engineering = FeatureEngineeringConfig()
        self.clustering = ClusteringConfig()
        self.evaluation = EvaluationConfig()
        self.paths = PathsConfig()
        
        self._create_directories()
    
    def _create_directories(self):
        """创建必要的目录"""
        for dir_path in [self.paths.OUTPUT_DIR, self.paths.CACHE_DIR, self.paths.LOG_DIR]:
            os.makedirs(dir_path, exist_ok=True)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            k: v.__dict__ if hasattr(v, '__dict__') else v 
            for k, v in self.__dict__.items()
        }
    
    def from_dict(self, config_dict: Dict[str, Any]) -> 'EnhancedConfig':
        """从字典加载配置"""
        for section_name, values in config_dict.items():
            if hasattr(self, section_name):
                section_obj = getattr(self, section_name)
                for key, value in values.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
        return self
    
    def save(self, filepath: str):
        """保存配置到文件"""
        import json
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    def load(self, filepath: str) -> 'EnhancedConfig':
        """从文件加载配置"""
        import json
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        return self.from_dict(config_dict)

# 默认配置实例
DEFAULT_CONFIG = EnhancedConfig()