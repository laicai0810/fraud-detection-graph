#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Louvain社区发现算法实现
基于图的社区检测方法，适用于风险群体识别 (v4 - 修复序列化Bug)
"""

import numpy as np
import cupy as cp
import pandas as pd
import cugraph
import cudf
from typing import Dict, Any, Optional, Tuple
from cuml.neighbors import NearestNeighbors as NearestNeighbors_GPU
import warnings

from base_clustering import BaseClusteringAlgorithm
from config import EnhancedConfig

class LouvainClustering(BaseClusteringAlgorithm):
    """Louvain社区发现算法"""
    
    def __init__(self, config: EnhancedConfig):
        super().__init__(config, name="Louvain")
        self.resolution = 1.0
        self.n_neighbors = 30
        self.max_iter = 100
        self.graph = None # 初始化为None
        self.X_train_ = None
        self.modularity_ = None
        
    def set_params(self, **params) -> 'LouvainClustering':
        self.resolution = params.get('resolution', self.resolution)
        self.n_neighbors = params.get('n_neighbors', self.n_neighbors)
        self.max_iter = params.get('max_iter', self.max_iter)
        return self
    
    def get_params(self) -> Dict[str, Any]:
        return {
            'resolution': self.resolution,
            'n_neighbors': self.n_neighbors,
            'max_iter': self.max_iter
        }
    
    def fit(self, X: np.ndarray) -> 'LouvainClustering':
        """训练Louvain聚类 (精简输出)"""
        self.X_train_ = X.copy()
        
        with cp.cuda.Device(self.gpu_id):
            X_gpu = cp.asarray(X, dtype=cp.float32)
            
            edges_df = self._build_knn_graph_gpu(X_gpu)
            
            # 临时创建图对象
            graph = cugraph.Graph(directed=False)
            graph.from_cudf_edgelist(
                edges_df, 
                source='src', 
                destination='dst',
                edge_attr='weight'
            )
            
            partition_df, modularity = cugraph.louvain(
                graph,
                resolution=self.resolution,
                max_iter=self.max_iter
            )
            
            self.labels_ = partition_df.sort_values('vertex').to_pandas()['partition'].values
            self.modularity_ = modularity

            min_size = self.config.clustering.MIN_CLUSTER_SIZE
            cluster_counts = pd.Series(self.labels_).value_counts()
            small_clusters = cluster_counts[cluster_counts < min_size].index.tolist()
            if small_clusters:
                self.labels_[np.isin(self.labels_, small_clusters)] = -1
            
            unique_labels = np.unique(self.labels_[self.labels_ != -1])
            self.n_clusters_ = len(unique_labels)
            
        self.is_fitted = True
        # --- 核心修复：在使用完毕后，将不可序列化的图对象清空 ---
        self.graph = None 
        # ---------------------------------------------------
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测新数据的社区标签 (基于加权连接强度的鲁棒方法)"""
        if not self.is_fitted or self.X_train_ is None:
            raise RuntimeError("模型尚未训练或训练数据未保存，请先调用fit方法")

        with cp.cuda.Device(self.gpu_id):
            nbrs = NearestNeighbors_GPU(n_neighbors=self.n_neighbors)
            X_train_gpu = cp.asarray(self.X_train_, dtype=cp.float32)
            nbrs.fit(X_train_gpu)

            X_gpu = cp.asarray(X, dtype=cp.float32)
            distances_gpu, indices_gpu = nbrs.kneighbors(X_gpu)

            median_dist_sq = cp.median(distances_gpu)**2
            if median_dist_sq == 0: median_dist_sq = 1.0
            weights_gpu = cp.exp(- (distances_gpu**2) / (2 * median_dist_sq))
            
            neighbor_labels_gpu = cp.asarray(self.labels_)[indices_gpu]
            
            unique_train_labels = cp.unique(self.labels_[self.labels_ != -1])
            if len(unique_train_labels) == 0:
                return cp.full(X.shape[0], -1, dtype=cp.int32).get()

            predictions = cp.full(X.shape[0], -1, dtype=cp.int32)
            max_strength = cp.zeros(X.shape[0], dtype=cp.float32)

            # 初始化predictions为一个不可能的标签值，确保第一次比较时能被赋值
            first_label = unique_train_labels[0]
            predictions.fill(first_label)
            
            # 计算第一个标签的强度
            label_mask = (neighbor_labels_gpu == first_label)
            max_strength = cp.sum(weights_gpu * label_mask, axis=1)

            # 从第二个标签开始比较
            for label in unique_train_labels[1:]:
                label_mask = (neighbor_labels_gpu == label)
                strength_to_label = cp.sum(weights_gpu * label_mask, axis=1)
                
                update_mask = strength_to_label > max_strength
                predictions[update_mask] = label
                max_strength = cp.maximum(max_strength, strength_to_label)

        return cp.asnumpy(predictions)

    def _build_knn_graph_gpu(self, X_gpu: cp.ndarray) -> cudf.DataFrame:
        n_samples = X_gpu.shape[0]
        
        nbrs = NearestNeighbors_GPU(n_neighbors=self.n_neighbors)
        nbrs.fit(X_gpu)
        distances, indices = nbrs.kneighbors(X_gpu)
        
        src = cp.arange(n_samples, dtype=cp.int32).repeat(self.n_neighbors)
        dst = indices.flatten().astype(cp.int32)
        
        median_dist_sq = cp.median(distances)**2
        if median_dist_sq == 0:
            median_dist_sq = 1.0
            
        weights = cp.exp(- (distances**2) / (2 * median_dist_sq))
        weights = weights.flatten()
        
        return cudf.DataFrame({'src': src, 'dst': dst, 'weight': weights})
    
    def evaluate_clustering(self, X: np.ndarray, y_true: Optional[np.ndarray] = None) -> Dict[str, float]:
        metrics = super().evaluate_clustering(X, y_true)
        if self.modularity_ is not None:
            metrics['modularity'] = self.modularity_
        return metrics

class LeidenClustering(LouvainClustering):
    """Leiden算法, 继承了小簇合并和鲁棒预测逻辑 (修复序列化Bug)"""
    
    def __init__(self, config: EnhancedConfig):
        super().__init__(config)
        self.name = "Leiden"
        
    def fit(self, X: np.ndarray) -> 'LeidenClustering':
        """训练Leiden聚类 (精简输出)"""
        self.X_train_ = X.copy()
        
        with cp.cuda.Device(self.gpu_id):
            X_gpu = cp.asarray(X, dtype=cp.float32)

            edges_df = self._build_knn_graph_gpu(X_gpu)
            
            graph = cugraph.Graph(directed=False)
            graph.from_cudf_edgelist(
                edges_df, 
                source='src', 
                destination='dst',
                edge_attr='weight'
            )
            
            partition_df, modularity = cugraph.leiden(
                graph,
                resolution=self.resolution,
                max_iter=self.max_iter
            )
            
            self.labels_ = partition_df.sort_values('vertex').to_pandas()['partition'].values
            self.modularity_ = modularity

            min_size = self.config.clustering.MIN_CLUSTER_SIZE
            cluster_counts = pd.Series(self.labels_).value_counts()
            small_clusters = cluster_counts[cluster_counts < min_size].index.tolist()
            if small_clusters:
                self.labels_[np.isin(self.labels_, small_clusters)] = -1
            
            unique_labels = np.unique(self.labels_[self.labels_ != -1])
            self.n_clusters_ = len(unique_labels)
            
        self.is_fitted = True
        # --- 核心修复：在使用完毕后，将不可序列化的图对象清空 ---
        self.graph = None
        # ---------------------------------------------------
        return self