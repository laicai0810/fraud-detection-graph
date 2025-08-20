#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用特征工程模块 - 支持训练/测试集合并处理 (v2.2 - UMAP解析并行化)
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
import ast
from tqdm.auto import tqdm
from typing import Optional 
from multiprocessing import Pool, cpu_count

warnings.filterwarnings('ignore')
os.environ['CUML_LOG_LEVEL'] = 'ERROR'
import cupy
from cuml.preprocessing import RobustScaler as RobustScaler_GPU
from cuml.manifold import UMAP as UMAP_GPU

from config import EnhancedConfig
from enhanced_feature_engineering import AdvancedFeatureEngineering
from enhanced_feature_selector import create_feature_selector
from gpu_manager import IntelligentGPUResourceManager
from cuml.decomposition import PCA as PCA_GPU
# --- 核心修改：将解析函数移至顶层，以便多进程调用 ---
def _parse_embedding_string_worker(s):
    """独立的worker函数，用于并行解析嵌入向量字符串。"""
    if pd.isna(s): return None
    try: 
        return ast.literal_eval(str(s))
    except (ValueError, SyntaxError): 
        return None
# ---------------------------------------------------

class UniversalFeatureProcessor:
    """通用特征处理器 - 项目流水线的核心特征引擎"""

    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.gpu_manager = IntelligentGPUResourceManager(min_free_memory_gb=config.system.GPU_MIN_FREE_MEMORY_GB)
        gpus = self.gpu_manager.find_available_gpus()
        self.gpu_id = gpus[0]['index'] if gpus else 0
        
        self.scaler, self.feature_selector, self.umap_reducer = None, None, None
        self.raw_feature_names, self.selected_feature_names = [], []
        
        self.advanced_feature_engineer = AdvancedFeatureEngineering(config)
        self.scaler, self.feature_selector, self.umap_reducer, self.pca_reducer = None, None, None, None 
        print(f"✅ 通用特征处理器初始化完成（GPU {self.gpu_id}）")

    def load_data(self, file_path: str) -> pd.DataFrame:
        """加载数据文件"""
        df = pd.read_csv(file_path)
        print(f"加载数据: {file_path}, shape: {df.shape}")
        return df
    def apply_pca_reduction(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """对DataFrame应用PCA进行降维和降噪"""
        if not self.config.feature_engineering.ENABLE_PCA_REDUCTION:
            return df
        
        print(f"\n应用PCA特征整合与降噪 (fit={fit})...")
        
        with cupy.cuda.Device(self.gpu_id):
            data_gpu = cupy.asarray(df.values, dtype=cupy.float32)
            
            if fit:
                n_components = self.config.feature_engineering.PCA_N_COMPONENTS
                self.pca_reducer = PCA_GPU(n_components=n_components, random_state=self.config.system.RANDOM_STATE)
                reduced_data_gpu = self.pca_reducer.fit_transform(data_gpu)
                print(f"  - PCA训练完成，{self.pca_reducer.n_components_}个主成分解释的方差比: {self.pca_reducer.explained_variance_ratio_.sum():.2%}")
            else:
                if not self.pca_reducer: raise RuntimeError("PCA reducer尚未训练")
                reduced_data_gpu = self.pca_reducer.transform(data_gpu)
            
            reduced_data = cupy.asnumpy(reduced_data_gpu)
        
        pca_cols = [f'pca_{i}' for i in range(reduced_data.shape[1])]
        return pd.DataFrame(reduced_data, columns=pca_cols, index=df.index)
    def engineer_and_transform(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """对给定的DataFrame执行所有不依赖于标签的特征工程和转换。"""
        print(f"\n{'='*60}\n特征工程 & 变换 (fit={fit})\n{'='*60}")
        
        face_features = self._process_face_embeddings(df, fit)
        engineered_df = self.advanced_feature_engineer.engineer_features(df, fit=fit)
        
        all_features_df = engineered_df
        if face_features is not None:
            umap_cols = [f'umap_{i}' for i in range(face_features.shape[1])]
            face_df = pd.DataFrame(face_features, columns=umap_cols, index=all_features_df.index)
            all_features_df = pd.concat([all_features_df, face_df], axis=1)
            
        all_features_df = all_features_df.loc[:,~all_features_df.columns.duplicated()].fillna(0)

        if fit:
            self.raw_feature_names = all_features_df.columns.tolist()
        else:
            if not self.raw_feature_names:
                raise RuntimeError("Processor has not been fitted. Raw feature names are unknown.")
            missing_cols = set(self.raw_feature_names) - set(all_features_df.columns)
            for c in missing_cols:
                all_features_df[c] = 0
            all_features_df = all_features_df[self.raw_feature_names]
            
        return all_features_df

    def select_features(self, X_train_df: pd.DataFrame, y_train: np.ndarray, method: str) -> pd.DataFrame:
        """仅在训练集上进行特征选择 (fit)。"""
        print(f"\n特征选择 (GPU XGBoost, 方法: {method})...")
        
        X_train_values = X_train_df.values
        feature_names = X_train_df.columns.tolist() # 获取特征名
        
        self.feature_selector = create_feature_selector('xgboost', gpu_id=self.gpu_id, config=self.config)
        
        # 将特征名传递给选择器
        self.feature_selector.calculate_feature_importance(X_train_values, y_train, feature_names=feature_names)
        
        if self.feature_selector.feature_importances_ is None:
            print("  - 特征重要性计算失败，保留所有特征。")
            self.selected_feature_names = X_train_df.columns.tolist()
            return X_train_df

        # 注意：select_features_by_importance 仍然使用 values，因为它内部处理索引
        _, selected_indices = self.feature_selector.select_features_by_importance(X_train_values, method=method)
        
        self.selected_feature_names = [feature_names[i] for i in selected_indices]
        
        print(f"  - 选择了 {len(self.selected_feature_names)} 个特征")
        return X_train_df[self.selected_feature_names]

    def apply_feature_selection(self, X_test_df: pd.DataFrame) -> pd.DataFrame:
        """将训练好的特征选择应用到测试集 (transform)。"""
        if not self.selected_feature_names:
            if not self.raw_feature_names:
                raise RuntimeError("Processor has not been fitted and no features were selected.")
            print("  - 警告：未选择任何特征，将使用所有原始特征。")
            return X_test_df[self.raw_feature_names]
        print("\n应用已训练的特征选择到测试集...")
        return X_test_df[self.selected_feature_names]

    def _process_face_embeddings(self, df: pd.DataFrame, fit: bool) -> Optional[np.ndarray]:
        col = self.config.data.FACE_EMBEDDING_COLUMN
        if col not in df.columns: return None
        print("\n处理人脸嵌入 (UMAP降维)...")
        
        print(f"  - [并行] 解析嵌入向量 (使用 {cpu_count()} 个核心)...")
        with Pool(processes=cpu_count()) as pool:
            tasks = df[col].tolist()
            parsed_list = list(tqdm(pool.imap(_parse_embedding_string_worker, tasks, chunksize=1000), total=len(tasks), desc="    解析进度"))
            parsed_embeddings = pd.Series(parsed_list, index=df.index)
        
        embeddings_list = parsed_embeddings.dropna().tolist()
        
        if not embeddings_list:
            warnings.warn("没有成功解析任何有效的人脸嵌入向量，跳过UMAP降维。")
            return None
            
        embeddings_array = np.array(embeddings_list, dtype=np.float32)
        full_embeddings = np.zeros((len(df), embeddings_array.shape[1]), dtype=np.float32)
        
        valid_indices = parsed_embeddings.dropna().index
        df_valid_indices = df.index.get_indexer_for(valid_indices)
        full_embeddings[df_valid_indices] = embeddings_array

        with cupy.cuda.Device(self.gpu_id):
            embeddings_gpu = cupy.asarray(full_embeddings)
            if fit:
                print(f"  - 训练UMAP模型 (GPU)...")
                self.umap_reducer = UMAP_GPU(n_components=self.config.data.UMAP_N_COMPONENTS, n_neighbors=self.config.data.UMAP_N_NEIGHBORS, random_state=self.config.system.RANDOM_STATE)
                reduced_embeddings_gpu = self.umap_reducer.fit_transform(embeddings_gpu)
            else:
                if not self.umap_reducer: raise RuntimeError("UMAP reducer尚未训练")
                print("  - 转换UMAP嵌入 (GPU)...")
                reduced_embeddings_gpu = self.umap_reducer.transform(embeddings_gpu)
            reduced_embeddings = cupy.asnumpy(reduced_embeddings_gpu)
            
        print(f"  - UMAP降维完成: {reduced_embeddings.shape}")
        return reduced_embeddings
        
    def _standardize_features(self, X: np.ndarray, fit: bool) -> np.ndarray:
        print("\n特征标准化 (GPU)...")
        with cupy.cuda.Device(self.gpu_id):
            X_gpu = cupy.asarray(X)
            if fit:
                self.scaler = RobustScaler_GPU()
                X_scaled_gpu = self.scaler.fit_transform(X_gpu)
            else:
                if self.scaler is None: raise RuntimeError("Scaler尚未训练")
                X_scaled_gpu = self.scaler.transform(X_gpu)
            X_scaled = cupy.asnumpy(X_scaled_gpu)
        return X_scaled
        
    def save_processor(self, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, 'feature_processor.pkl')
        with open(filepath, 'wb') as f: pickle.dump(self, f)
        print(f"✅ 特征处理器已保存: {filepath}")
    
    def load_processor(self, output_dir: str) -> bool:
        filepath = os.path.join(output_dir, 'feature_processor.pkl')
        if not os.path.exists(filepath): return False
        try:
            with open(filepath, 'rb') as f: loaded_processor = pickle.load(f)
            self.__dict__.update(loaded_processor.__dict__)
            print(f"✅ 特征处理器已加载: {filepath}")
            return True
        except Exception as e:
            print(f"❌ 加载特征处理器失败: {e}")
            return False

    def get_feature_names(self) -> list[str]:
        return self.selected_feature_names if self.selected_feature_names else self.raw_feature_names

    def __getstate__(self):
        state = self.__dict__.copy()
        if 'gpu_manager' in state:
            del state['gpu_manager']
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.gpu_manager = IntelligentGPUResourceManager(min_free_memory_gb=self.config.system.GPU_MIN_FREE_MEMORY_GB)