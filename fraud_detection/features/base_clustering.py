#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础聚类接口模块
提供统一的聚类算法接口和基础功能 (v3 - 输出优化 & 中文报告)
"""

import os
import time
import numpy as np
import pandas as pd
import cupy as cp
from typing import Dict, Any, Tuple, Optional, List, Type
from abc import ABC, abstractmethod
import sys
import io
from contextlib import redirect_stdout
import optuna

from config import EnhancedConfig

# 禁用 Optuna 的冗长日志
optuna.logging.set_verbosity(optuna.logging.WARNING)

class BaseClusteringAlgorithm(ABC):
    """聚类算法基类"""
    
    def __init__(self, config: EnhancedConfig, name: str = "BaseAlgorithm"):
        self.config = config
        self.name = name
        self.is_fitted = False
        self.labels_ = None
        self.n_clusters_ = 0
        self.gpu_id = config.system.PRIMARY_GPU_ID
        
    @abstractmethod
    def fit(self, X: np.ndarray) -> 'BaseClusteringAlgorithm':
        """训练聚类模型"""
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测新数据的聚类标签"""
        pass
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """训练并返回聚类标签"""
        self.fit(X)
        return self.labels_
    
    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """获取算法参数"""
        pass
    
    @abstractmethod
    def set_params(self, **params) -> 'BaseClusteringAlgorithm':
        """设置算法参数"""
        pass
    
    def evaluate_clustering(self, X: np.ndarray, y_true: Optional[np.ndarray] = None) -> Dict[str, float]:
        """评估聚类结果"""
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} 尚未训练")
        
        metrics = {
            'n_clusters': self.n_clusters_,
            'n_noise': np.sum(self.labels_ == -1) if self.labels_ is not None else 0,
            'noise_ratio': np.mean(self.labels_ == -1) if self.labels_ is not None else 0
        }
        
        if y_true is not None and self.labels_ is not None:
            cluster_metrics = self._calculate_cluster_metrics(self.labels_, y_true)
            metrics.update(cluster_metrics)
        
        return metrics
    
    def _calculate_cluster_metrics(self, labels: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """计算聚类的业务指标"""
        unique_labels = np.unique(labels[labels != -1])
        cluster_details = {}
        total_samples = len(labels)
        
        for label in unique_labels:
            mask = labels == label
            cluster_size = np.sum(mask)
            overdue_count = np.sum(y_true[mask])
            overdue_rate = overdue_count / cluster_size if cluster_size > 0 else 0
            
            cluster_details[int(label)] = {
                'size': int(cluster_size),
                'overdue_count': int(overdue_count),
                'overdue_rate': float(overdue_rate),
                'size_ratio': float(cluster_size / total_samples)
            }
        
        if cluster_details:
            risk_clusters = sorted(cluster_details.items(), 
                                 key=lambda x: x[1]['overdue_rate'], 
                                 reverse=True)[:5]
        else:
            risk_clusters = []
        
        return {
            'cluster_details': cluster_details,
            'top_risk_clusters': risk_clusters,
            'total_clusters': len(unique_labels)
        }
    
    def save_model(self, filepath: str):
        import pickle
        if not self.is_fitted:
            raise RuntimeError(f"{self.name} 尚未训练")
        
        model_state = {
            'name': self.name,
            'params': self.get_params(),
            'labels': self.labels_,
            'n_clusters': self.n_clusters_,
            'is_fitted': self.is_fitted,
            'X_train_': getattr(self, 'X_train_', None)
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_state, f)
    
    def load_model(self, filepath: str):
        import pickle
        with open(filepath, 'rb') as f:
            model_state = pickle.load(f)
        
        self.name = model_state['name']
        self.set_params(**model_state['params'])
        self.labels_ = model_state['labels']
        self.n_clusters_ = model_state['n_clusters']
        self.is_fitted = model_state['is_fitted']
        if 'X_train_' in model_state:
            self.X_train_ = model_state['X_train_']
        
        return self

class ClusteringOptimizer:
    """聚类算法优化器 (基于Optuna，输出优化 & 中文报告)"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.best_params = {}
        self.best_score = -np.inf
        self.optimization_history = []
    
    def optimize(self, algorithm_class: Type[BaseClusteringAlgorithm], 
                 X_train: np.ndarray, y_train: np.ndarray,
                 X_val: np.ndarray, y_val: np.ndarray, 
                 param_space: Dict[str, List]) -> Dict[str, Any]:
        """使用Optuna优化算法参数，并精简控制台输出"""
        print(f"\n开始使用Optuna优化 {algorithm_class.__name__} 参数 ({self.config.clustering.OPTIMIZATION_TRIALS}轮)...")
        
        def objective(trial: optuna.trial.Trial) -> float:
            params = {}
            for name, space in param_space.items():
                if isinstance(space, tuple) and len(space) == 2:
                    if isinstance(space[0], int):
                        params[name] = trial.suggest_int(name, space[0], space[1])
                    else:
                        params[name] = trial.suggest_float(name, space[0], space[1])
                else: 
                    params[name] = trial.suggest_categorical(name, space)
            
            try:
                algorithm = algorithm_class(self.config).set_params(**params)
                
                # --- 控制台输出精简化 ---
                f = io.StringIO()
                with redirect_stdout(f):
                    algorithm.fit(X_train)
                # -------------------------
                
                train_metrics = algorithm.evaluate_clustering(X_train, y_train)
                val_pred_labels = algorithm.predict(X_val)
                val_metrics_details = self._evaluate_predictions(val_pred_labels, y_val)
                
                score = self._calculate_optimization_score(train_metrics, val_metrics_details)
                
                # --- 增强的实时风险簇监控 ---
                train_risk_clusters = train_metrics.get('top_risk_clusters', [])
                risk_str = "无"
                if train_risk_clusters:
                    top_train_cluster_id, top_train_info = train_risk_clusters[0]
                    
                    val_info_str = " (在验证集消失)"
                    if top_train_cluster_id in val_metrics_details:
                        top_val_info = val_metrics_details[top_train_cluster_id]
                        val_info_str = f" -> 验证集(率:{top_val_info['overdue_rate']:.1%}, 占比:{top_val_info['size_ratio']:.1%})"
                    
                    risk_str = (f"训练集最高风险簇 {top_train_cluster_id} "
                                f"(率:{top_train_info['overdue_rate']:.1%}, 占比:{top_train_info['size_ratio']:.1%})"
                                f"{val_info_str}")

                print(f"  Trial {trial.number}: 得分={score:.4f}, 簇数={train_metrics['n_clusters']}. {risk_str}")
                # -------------------------

                trial.set_user_attr("train_metrics", train_metrics)
                trial.set_user_attr("val_metrics_details", val_metrics_details)

                return score
            except Exception as e:
                print(f"  Trial {trial.number} 失败: {e}")
                return -1e9
        
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=self.config.clustering.OPTIMIZATION_TRIALS, 
                       timeout=self.config.clustering.OPTIMIZATION_TIMEOUT)
        
        if study.best_trial and study.best_trial.value > -1e9:
            self.best_params = study.best_trial.params
            self.best_score = study.best_trial.value
            self.optimization_history = study.trials
            
            print("\n" + "="*50)
            print("📈 Optuna 优化完成")
            print(f"  - 最佳得分: {self.best_score:.4f}")
            print(f"  - 最佳参数: {self.best_params}")
            print("="*50)
            
            # 传递算法名称以生成规范的文件名
            self._generate_best_trial_report(study.best_trial, algorithm_class.__name__)
        else:
            print("⚠️ Optuna 优化未能找到任何成功的试验。")

        return {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'history': [t.user_attrs for t in self.optimization_history if t.user_attrs]
        }
    
    def _evaluate_predictions(self, y_pred: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        unique_labels, counts = np.unique(y_pred, return_counts=True)
        details = {}
        total_samples = len(y_pred)

        for label, size in zip(unique_labels, counts):
            if label == -1: continue
            mask = y_pred == label
            overdue_rate = np.mean(y_true[mask])
            details[int(label)] = {
                'size': int(size),
                'overdue_rate': float(overdue_rate),
                'size_ratio': float(size / total_samples)
            }
        return details

    def _calculate_optimization_score(self, train_metrics: Dict, val_metrics_details: Dict) -> float:
        n_clusters = train_metrics.get('n_clusters', 0)
        if n_clusters > self.config.clustering.MAX_CLUSTER_COUNT or n_clusters == 0:
            return -1e9 + n_clusters

        score = 0.0
        stability_penalty = 0.0
        
        train_details = train_metrics.get('cluster_details', {})
        if not train_details:
             return -1e8

        for cid, train_info in train_details.items():
            score += train_info['overdue_rate'] * 10
            score += np.log1p(train_info['size']) * 0.5
            
            val_info = val_metrics_details.get(cid)
            if val_info:
                rate_decay = val_info['overdue_rate'] / (train_info['overdue_rate'] + 1e-6)
                if rate_decay < self.config.evaluation.STABILITY_DECAY_TOLERANCE:
                    stability_penalty += (self.config.evaluation.STABILITY_DECAY_TOLERANCE - rate_decay) * 5
                
                size_ratio_decay = val_info['size_ratio'] / (train_info['size_ratio'] + 1e-6)
                if size_ratio_decay < 0.5:
                     stability_penalty += (0.5 - size_ratio_decay) * 2
            else:
                stability_penalty += 2
        
        score -= train_metrics.get('noise_ratio', 0) * 5
        
        return score - stability_penalty

    def _generate_best_trial_report(self, best_trial: optuna.trial.FrozenTrial, algo_name: str):
        """为最佳试验生成详细的中文报告并按规范命名保存"""
        print("\n生成最佳试验详细报告...")
        
        train_metrics = best_trial.user_attrs.get("train_metrics", {})
        val_metrics_details = best_trial.user_attrs.get("val_metrics_details", {})
        
        train_details = train_metrics.get('cluster_details', {})
        
        all_cluster_ids = sorted(list(set(train_details.keys()) | set(val_metrics_details.keys())))
        
        report_data = []
        for cid in all_cluster_ids:
            train_info = train_details.get(cid, {})
            val_info = val_metrics_details.get(cid, {})
            
            train_rate = train_info.get('overdue_rate', 0)
            val_rate = val_info.get('overdue_rate', 0)
            train_size_ratio = train_info.get('size_ratio', 0)
            val_size_ratio = val_info.get('size_ratio', 0)
            
            rate_decay = val_rate / (train_rate + 1e-6) if train_rate > 0 else 0
            size_decay = val_size_ratio / (train_size_ratio + 1e-6) if train_size_ratio > 0 else 0
            
            report_data.append({
                '簇ID': cid,
                '训练集逾期率': train_rate,
                '训练集样本占比': train_size_ratio,
                '验证集逾期率': val_rate,
                '验证集样本占比': val_size_ratio,
                '逾期率衰减': rate_decay,
                '规模占比衰减': size_decay,
                '稳定性得分': (rate_decay + size_decay) / 2 if rate_decay > 0 else 0,
                '训练集样本数': train_info.get('size', 0),
                '验证集样本数': val_info.get('size', 0),
            })

        report_df = pd.DataFrame(report_data).fillna(0)
        report_df = report_df.sort_values(by='稳定性得分', ascending=False)
        
        print("\n--- 最佳参数组表现 (按稳定性排序) ---")
        # 调整打印格式，使其更易读
        with pd.option_context('display.max_rows', None, 'display.width', 1000):
            print(report_df[['簇ID', '训练集逾期率', '验证集逾期率', '训练集样本占比', '验证集样本占比', '稳定性得分']].to_string(index=False, float_format="%.4f"))
        print("------------------------------------------")

        # 使用算法名来命名报告文件
        output_dir = os.path.join(self.config.paths.OUTPUT_DIR, algo_name.lower())
        os.makedirs(output_dir, exist_ok=True)
        report_path = os.path.join(output_dir, f"{algo_name.lower()}_best_trial_validation_report.csv")
        report_df.to_csv(report_path, index=False, encoding='utf-8-sig')
        print(f"✅ 详细验证报告已保存: {report_path}")