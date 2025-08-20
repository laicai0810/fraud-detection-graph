#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多算法聚类主程序
使用封装好的模块运行多种聚类算法
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import warnings
import gc
from typing import Dict, Any, List, Tuple

warnings.filterwarnings('ignore')

# 导入配置和基础模块
from config.setting import EnhancedConfig, DEFAULT_CONFIG
from utils.analysis_utils import align_dataframe_columns
from enhanced_feature_engineering import AdvancedFeatureEngineering
from base_clustering import ClusteringOptimizer

# 导入聚类算法
from louvain_clustering import LouvainClustering, LeidenClustering
from spectral_clustering import SpectralClustering
from affinity_propagation import AffinityPropagationClustering
from optics_clustering import OPTICSClustering

class MultiClusteringPipeline:
    """多算法聚类流水线"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
        self.feature_engineer = AdvancedFeatureEngineering(config)
        self.optimizer = ClusteringOptimizer(config)
        self.results = {}
        
        # 可用的聚类算法
        self.available_algorithms = {
            'louvain': LouvainClustering,
            'leiden': LeidenClustering,
            'spectral': SpectralClustering,
            'affinity_propagation': AffinityPropagationClustering,
            'optics': OPTICSClustering
        }
    
    def load_and_prepare_data(self, train_path: str, test_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
        """加载并准备数据"""
        print("\n" + "="*80)
        print("步骤1: 数据加载与预处理")
        print("="*80)
        
        # 加载数据
        print("\n加载数据文件...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        print(f"  - 训练集: {train_df.shape}")
        print(f"  - 测试集: {test_df.shape}")
        
        # 对齐列
        train_df, test_df = align_dataframe_columns(train_df, test_df)
        
        # 提取标签
        label_col = self.config.data.LABEL_COLUMN
        y_train = None
        if label_col in train_df.columns:
            y_train = train_df[label_col].values
            train_df = train_df.drop(columns=[label_col])
            print(f"  - 提取标签列: {label_col}")
            print(f"  - 逾期率: {np.mean(y_train):.2%}")
        
        # 特征工程
        print("\n执行增强特征工程...")
        X_train = self.feature_engineer.engineer_features(train_df, fit=True)
        X_test = self.feature_engineer.engineer_features(test_df, fit=False)
        
        # 特征标准化
        from sklearn.preprocessing import RobustScaler
        scaler = RobustScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        print(f"\n最终特征维度:")
        print(f"  - 训练集: {X_train.shape}")
        print(f"  - 测试集: {X_test.shape}")
        
        return X_train, X_test, y_train, test_df
    
    def split_validation_data(self, X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2) -> Tuple:
        """划分训练和验证集"""
        n_samples = len(X)
        n_val = int(n_samples * val_ratio)
        
        # 随机划分
        indices = np.random.permutation(n_samples)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]
        
        X_train = X[train_indices]
        y_train = y[train_indices] if y is not None else None
        X_val = X[val_indices]
        y_val = y[val_indices] if y is not None else None
        
        return X_train, y_train, X_val, y_val
    
    def run_clustering_algorithm(self, algorithm_name: str, X_train: np.ndarray, y_train: np.ndarray,
                               X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray) -> Dict[str, Any]:
        """运行单个聚类算法"""
        print(f"\n{'='*80}")
        print(f"运行 {algorithm_name.upper()} 聚类算法")
        print(f"{'='*80}")
        
        if algorithm_name not in self.available_algorithms:
            print(f"错误: 未知算法 {algorithm_name}")
            return None
        
        # 获取算法类
        AlgorithmClass = self.available_algorithms[algorithm_name]
        
        # 定义参数搜索空间
        param_spaces = {
            'louvain': {
                'resolution': [0.5, 1.0, 1.5, 2.0],
                'n_neighbors': [20, 30, 50]
            },
            'leiden': {
                'resolution': [0.5, 1.0, 1.5, 2.0],
                'n_neighbors': [20, 30, 50]
            },
            'spectral': {
                'n_clusters': [8, 10, 12, 15],
                'n_neighbors': [20, 30, 40],
                'gamma': [0.1, 1.0, 10.0]
            },
            'affinity_propagation': {
                'damping': [0.5, 0.7, 0.9],
                'preference': [None]  # 自动选择
            },
            'optics': {
                'min_samples': [5, 10, 20],
                'xi': [0.01, 0.05, 0.1]
            }
        }
        
        # 参数优化
        if y_train is not None and algorithm_name in param_spaces:
            print("\n开始参数优化...")
            optimization_result = self.optimizer.optimize(
                AlgorithmClass,
                X_train, y_train,
                X_val, y_val,
                param_spaces[algorithm_name]
            )
            best_params = optimization_result['best_params']
            print(f"\n最佳参数: {best_params}")
        else:
            best_params = {}
        
        # 使用最佳参数训练最终模型
        print("\n训练最终模型...")
        algorithm = AlgorithmClass(self.config)
        algorithm.set_params(**best_params)
        
        # 在完整训练数据上训练
        X_full_train = np.vstack([X_train, X_val])
        algorithm.fit(X_full_train)
        
        # 评估
        if y_train is not None:
            y_full_train = np.hstack([y_train, y_val])
            train_metrics = algorithm.evaluate_clustering(X_full_train, y_full_train)
            print("\n训练集评估:")
            self._print_metrics(train_metrics)
        else:
            train_metrics = algorithm.evaluate_clustering(X_full_train)
        
        # 预测测试集
        print("\n预测测试集...")
        start_time = time.time()
        test_predictions = algorithm.predict(X_test)
        prediction_time = time.time() - start_time
        
        print(f"  - 预测时间: {prediction_time:.2f}秒")
        print(f"  - 预测样本数: {len(test_predictions)}")
        
        # 保存结果
        result = {
            'algorithm': algorithm,
            'best_params': best_params,
            'train_metrics': train_metrics,
            'test_predictions': test_predictions,
            'prediction_time': prediction_time
        }
        
        return result
    
    def _print_metrics(self, metrics: Dict[str, Any]):
        """打印评估指标"""
        print(f"  - 簇数量: {metrics.get('n_clusters', 'N/A')}")
        print(f"  - 噪声比例: {metrics.get('noise_ratio', 0):.2%}")
        
        if 'top_risk_clusters' in metrics:
            print("\n  风险最高的簇:")
            for cluster_id, info in metrics['top_risk_clusters'][:3]:
                print(f"    - 簇 {cluster_id}: 逾期率={info['overdue_rate']:.2%}, "
                      f"大小={info['size']}, 占比={info['size_ratio']:.2%}")
        
        # 打印算法特定指标
        for key, value in metrics.items():
            if key not in ['n_clusters', 'noise_ratio', 'cluster_details', 'top_risk_clusters']:
                if isinstance(value, float):
                    print(f"  - {key}: {value:.4f}")
                else:
                    print(f"  - {key}: {value}")
    
    def save_results(self, algorithm_name: str, result: Dict[str, Any], test_df: pd.DataFrame):
        """保存聚类结果"""
        output_dir = self.config.paths.OUTPUT_DIR
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存预测结果
        predictions = result['test_predictions']
        output_df = pd.DataFrame({
            self.config.data.ID_COLUMN: test_df[self.config.data.ID_COLUMN],
            'cluster_id': predictions
        })
        
        output_path = os.path.join(output_dir, f"{algorithm_name}_predictions.csv")
        output_df.to_csv(output_path, index=False)
        print(f"\n预测结果已保存到: {output_path}")
        
        # 保存模型
        model_path = os.path.join(output_dir, f"{algorithm_name}_model.pkl")
        result['algorithm'].save_model(model_path)
        print(f"模型已保存到: {model_path}")
        
        # 保存评估报告
        report_path = os.path.join(output_dir, f"{algorithm_name}_report.txt")
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"{algorithm_name.upper()} 聚类报告\n")
            f.write("="*50 + "\n\n")
            
            f.write("最佳参数:\n")
            for k, v in result['best_params'].items():
                f.write(f"  {k}: {v}\n")
            
            f.write("\n训练集指标:\n")
            for k, v in result['train_metrics'].items():
                if k not in ['cluster_details', 'top_risk_clusters']:
                    f.write(f"  {k}: {v}\n")
            
            f.write(f"\n预测时间: {result['prediction_time']:.2f}秒\n")
            f.write(f"预测样本数: {len(predictions)}\n")
        
        print(f"评估报告已保存到: {report_path}")
    
    def run_all_algorithms(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, test_df: pd.DataFrame):
        """运行所有算法"""
        # 划分验证集
        X_train_split, y_train_split, X_val, y_val = self.split_validation_data(X_train, y_train)
        
        # 运行每个算法
        for algorithm_name in self.available_algorithms.keys():
            try:
                result = self.run_clustering_algorithm(
                    algorithm_name,
                    X_train_split, y_train_split,
                    X_val, y_val,
                    X_test
                )
                
                if result:
                    self.results[algorithm_name] = result
                    self.save_results(algorithm_name, result, test_df)
                    
                # 清理内存
                gc.collect()
                
            except Exception as e:
                print(f"\n错误: {algorithm_name} 算法运行失败")
                print(f"原因: {str(e)}")
                import traceback
                traceback.print_exc()
    
    def compare_results(self):
        """比较不同算法的结果"""
        if not self.results:
            print("\n没有可比较的结果")
            return
        
        print("\n" + "="*80)
        print("算法性能比较")
        print("="*80)
        
        comparison_data = []
        
        for algo_name, result in self.results.items():
            metrics = result['train_metrics']
            row = {
                '算法': algo_name.upper(),
                '簇数': metrics.get('n_clusters', 'N/A'),
                '噪声比例': f"{metrics.get('noise_ratio', 0):.2%}",
                '预测时间(秒)': f"{result['prediction_time']:.2f}"
            }
            
            # 添加最高风险簇的逾期率
            if 'top_risk_clusters' in metrics and metrics['top_risk_clusters']:
                top_risk = metrics['top_risk_clusters'][0][1]['overdue_rate']
                row['最高风险簇逾期率'] = f"{top_risk:.2%}"
            
            comparison_data.append(row)
        
        # 打印比较表格
        comparison_df = pd.DataFrame(comparison_data)
        print("\n" + comparison_df.to_string(index=False))
        
        # 保存比较结果
        output_path = os.path.join(self.config.paths.OUTPUT_DIR, "algorithm_comparison.csv")
        comparison_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n比较结果已保存到: {output_path}")


def main():
    """主函数"""
    start_time = time.time()
    
    # 使用默认配置
    config = DEFAULT_CONFIG
    
    print("\n" + "="*80)
    print("多算法风控聚类系统")
    print("="*80)
    
    # 设置数据路径
    train_path = "/home/risk/Shuxiang/data/df_20wTr.csv"
    test_path = "/home/risk/Shuxiang/data/df_NEW.csv"
    
    # 创建流水线
    pipeline = MultiClusteringPipeline(config)
    
    try:
        # 加载和准备数据
        X_train, X_test, y_train, test_df = pipeline.load_and_prepare_data(train_path, test_path)
        
        # 运行所有算法
        pipeline.run_all_algorithms(X_train, y_train, X_test, test_df)
        
        # 比较结果
        pipeline.compare_results()
        
        total_time = time.time() - start_time
        print(f"\n总运行时间: {total_time/60:.1f} 分钟")
        print("\n✅ 所有算法运行完成!")
        
    except Exception as e:
        print(f"\n❌ 发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)