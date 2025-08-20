#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU优化的OPTICS聚类算法实现
使用cuML组件加速，并使用标准库重新实现核心排序逻辑以解决兼容性问题
"""

import numpy as np
import cupy as cp
from typing import Dict, Any, Optional, List, Tuple
from cuml.neighbors import NearestNeighbors as NearestNeighbors_GPU
import warnings
from heapq import heappush, heappop

from base_clustering import BaseClusteringAlgorithm
from config import EnhancedConfig

class GPUOptimizedOPTICS(BaseClusteringAlgorithm):
    """GPU优化的OPTICS聚类算法 (移除sklearn内部依赖)"""
    
    def __init__(self, config: EnhancedConfig):
        super().__init__(config, name="GPU_OPTICS")
        self.min_samples = 10
        self.max_eps = np.inf
        self.min_cluster_size = None
        self.xi = 0.05
        self.metric = 'euclidean'
        self.X_train_ = None
        
        self.reachability_ = None
        self.ordering_ = None
        self.core_distances_ = None
        self.predecessor_ = None
        
    def set_params(self, **params) -> 'GPUOptimizedOPTICS':
        self.min_samples = params.get('min_samples', self.min_samples)
        self.max_eps = params.get('max_eps', np.inf)
        self.min_cluster_size = params.get('min_cluster_size', self.min_cluster_size)
        self.xi = params.get('xi', self.xi)
        self.metric = params.get('metric', self.metric)
        return self
    
    def get_params(self) -> Dict[str, Any]:
        return {
            'min_samples': self.min_samples,
            'max_eps': self.max_eps,
            'min_cluster_size': self.min_cluster_size,
            'xi': self.xi,
            'metric': self.metric
        }
    
    def fit(self, X: np.ndarray) -> 'GPUOptimizedOPTICS':
        print(f"\n训练GPU优化OPTICS (min_samples={self.min_samples}, xi={self.xi})")
        
        n_samples = len(X)
        self.X_train_ = X.copy()
        
        if self.min_cluster_size is None:
            self.min_cluster_size = self.min_samples
        
        with cp.cuda.Device(self.gpu_id):
            X_gpu = cp.asarray(X, dtype=cp.float32)
            
            # --- GPU 加速部分 ---
            print("  - 使用GPU批量计算邻居和核心距离...")
            # 计算所有点的k个邻居，这是最耗时的步骤
            nn = NearestNeighbors_GPU(n_neighbors=self.min_samples, metric=self.metric)
            nn.fit(X_gpu)
            distances_gpu, indices_gpu = nn.kneighbors(X_gpu)
            
            # 核心距离是到第 k 个邻居的距离 (k = min_samples)
            # cuML的kneighbors包括点本身，所以索引是 min_samples - 1
            self.core_distances_ = cp.asnumpy(distances_gpu[:, self.min_samples - 1])
            
            # 将邻居信息传输到CPU，为串行排序做准备
            neighbors = cp.asnumpy(indices_gpu)
            
            # --- CPU 串行排序部分 ---
            print("  - 在CPU上构建OPTICS排序...")
            self.ordering_, self.reachability_, self.predecessor_ = self._compute_ordering_cpu(
                n_samples, neighbors, self.core_distances_
            )
            
            print("  - 使用Xi方法提取聚类...")
            self.labels_ = self._extract_xi_clusters()
            
            unique_labels = np.unique(self.labels_[self.labels_ != -1])
            self.n_clusters_ = len(unique_labels)
            
            print(f"  - 完成! 发现 {self.n_clusters_} 个簇")
            
        self.is_fitted = True
        return self

    def _compute_ordering_cpu(self, n_samples, neighbors, core_distances):
        """在CPU上使用优先队列实现OPTICS的串行排序构建逻辑"""
        # 初始化
        reachability = np.full(n_samples, np.inf, dtype=np.float32)
        predecessor = np.full(n_samples, -1, dtype=int)
        ordering = np.zeros(n_samples, dtype=int)
        
        processed = np.zeros(n_samples, dtype=bool)
        order_idx = 0
        
        for i in range(n_samples):
            if processed[i]:
                continue
            
            processed[i] = True
            ordering[order_idx] = i
            order_idx += 1
            
            # 如果不是核心点，则跳过
            if core_distances[i] == np.inf:
                continue
                
            # 使用优先队列（heapq）管理种子点
            seeds = []
            
            # 更新邻居的可达性
            self._update_seeds(seeds, i, neighbors, core_distances, reachability, predecessor, processed)

            while seeds:
                # 弹出下一个最近的可达点
                _, p = heappop(seeds)
                
                if processed[p]:
                    continue

                processed[p] = True
                ordering[order_idx] = p
                order_idx += 1
                
                if core_distances[p] != np.inf:
                    self._update_seeds(seeds, p, neighbors, core_distances, reachability, predecessor, processed)

        return ordering, reachability, predecessor

    def _update_seeds(self, seeds, p_core, neighbors, core_distances, reachability, predecessor, processed):
        """辅助函数，用于更新优先队列"""
        core_dist = core_distances[p_core]
        
        for p_neighbor in neighbors[p_core]:
            if processed[p_neighbor]:
                continue
            
            # 计算两点间的真实距离（这里用邻居查找的距离近似）
            # 注意：这是一个简化，严格实现需要重新计算距离，但通常是可接受的
            # 为简单起见，我们假设KNN返回的距离是准确的
            
            # 新的可达距离
            new_reach_dist = max(core_dist, np.linalg.norm(self.X_train_[p_core] - self.X_train_[p_neighbor]))
            
            if new_reach_dist < reachability[p_neighbor]:
                reachability[p_neighbor] = new_reach_dist
                predecessor[p_neighbor] = p_core
                heappush(seeds, (new_reach_dist, p_neighbor))


    def _extract_xi_clusters(self) -> np.ndarray:
        """使用Xi方法从可达图提取聚类"""
        reachability_plot = self.reachability_[self.ordering_]
        
        labels = np.full(len(self.ordering_), -1, dtype=int)
        cluster_id = 0
        
        # 在可达图中寻找陡峭的下降/上升点
        steep_down_points = []
        steep_up_points = []
        for i in range(1, len(reachability_plot)):
            # 避免inf值
            if np.isfinite(reachability_plot[i-1]) and np.isfinite(reachability_plot[i]):
                mib = reachability_plot[i - 1]
                if mib > 0:
                    xi_val = (reachability_plot[i] - mib) / mib
                    if xi_val < -self.xi:
                        steep_down_points.append(i)
                    elif xi_val > self.xi:
                        steep_up_points.append(i)

        # 从下降点开始构建簇
        current_s_down = 0
        for i in range(len(steep_down_points)):
            s_down = steep_down_points[i]
            
            # 找到对应的上升点
            s_up_candidates = [s for s in steep_up_points if s > s_down]
            if not s_up_candidates:
                s_up = len(reachability_plot)
            else:
                s_up = s_up_candidates[0]
            
            # 检查簇大小
            if s_up - s_down >= self.min_cluster_size:
                cluster_indices = self.ordering_[s_down:s_up]
                labels[cluster_indices] = cluster_id
                cluster_id += 1

        return labels
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("模型尚未训练")
        
        print(f"\n预测 {len(X)} 个新样本...")
        
        with cp.cuda.Device(self.gpu_id):
            X_gpu = cp.asarray(X, dtype=cp.float32)
            X_train_gpu = cp.asarray(self.X_train_, dtype=cp.float32)
            
            nn = NearestNeighbors_GPU(n_neighbors=1, metric=self.metric)
            nn.fit(X_train_gpu)
            distances_gpu, indices_gpu = nn.kneighbors(X_gpu)
            
            distances = cp.asnumpy(distances_gpu).ravel()
            indices = cp.asnumpy(indices_gpu).ravel()

            predictions = np.full(len(X), -1, dtype=int)
            neighbor_core_distances = self.core_distances_[indices]
            
            # 只有当新样本与邻居的距离小于邻居的核心距离时，才认为它们是密度可达的
            mask = (distances <= neighbor_core_distances) & np.isfinite(neighbor_core_distances)
            
            predictions[mask] = self.labels_[indices[mask]]

        return predictions