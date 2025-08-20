# fraud_detection/pipeline.py

import os
import time
import pandas as pd
import joblib
from typing import Dict, Any

from .config.settings import AppConfig
from .features.feature_engineering import UniversalFeatureProcessor
from .clustering.leiden_clustering import LeidenClustering
from .clustering.optics_clustering import GPUOptimizedOPTICS


# 可以轻松导入更多算法
# from .clustering.dbscan_clustering import DBSCANClustering

class FraudDetectionPipeline:
    """
    团体欺诈识别统一工作流管道。
    """

    def __init__(self, config: AppConfig):
        """
        初始化管道。

        Args:
            config (AppConfig): 项目配置对象。
        """
        self.config = config
        self.feature_processor = None
        self.model = None

        # 算法工厂，便于扩展
        self.clustering_algorithms = {
            "leiden": LeidenClustering,
            "optics": GPUOptimizedOPTICS,
            # "dbscan": DBSCANClustering, # 示例：未来可添加
        }

    def _prepare_data(self) -> (pd.DataFrame, pd.DataFrame, pd.Series):
        """加载并预处理数据。"""
        print("--- 步骤 1: 加载和准备数据 ---")
        # 此处集成 UniversalFeatureProcessor 的逻辑
        self.feature_processor = UniversalFeatureProcessor(self.config)

        train_df = self.feature_processor.load_data(self.config.paths.TRAIN_CSV_PATH)
        test_df = self.feature_processor.load_data(self.config.paths.TEST_CSV_PATH)

        y_train = train_df[self.config.data.LABEL_COLUMN]

        print("--- 步骤 2: 特征工程 ---")
        X_train_featured = self.feature_processor.engineer_and_transform(train_df, fit=True)
        X_test_featured = self.feature_processor.engineer_and_transform(test_df, fit=False)

        # ... 此处可以添加PCA、特征选择和标准化等步骤 ...
        X_train_scaled = self.feature_processor._standardize_features(X_train_featured.values, fit=True)
        X_test_scaled = self.feature_processor._standardize_features(X_test_featured.values, fit=False)

        return X_train_scaled, X_test_scaled, test_df

    def train(self, algorithm_name: str, params: Dict[str, Any] = None):
        """
        训练欺诈检测模型。

        Args:
            algorithm_name (str): 要使用的聚类算法名称 (例如, 'leiden')。
            params (Dict[str, Any], optional): 算法的超参数。 Defaults to None.
        """
        if algorithm_name not in self.clustering_algorithms:
            raise ValueError(f"未知的算法: {algorithm_name}. 可用算法: {list(self.clustering_algorithms.keys())}")

        X_train, _, _ = self._prepare_data()

        print(f"--- 步骤 3: 使用 {algorithm_name.upper()} 算法进行模型训练 ---")

        self.model = self.clustering_algorithms[algorithm_name](self.config)

        if params:
            self.model.set_params(**params)

        start_time = time.time()
        self.model.fit(X_train)
        end_time = time.time()

        print(f"模型训练完成，耗时: {end_time - start_time:.2f} 秒")

        # 评估模型
        metrics = self.model.evaluate_clustering(X_train)
        print("训练集评估指标:")
        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"  - {key}: {value:.4f}")
            else:
                print(f"  - {key}: {value}")

    def predict(self, new_data_path: str = None) -> pd.DataFrame:
        """
        对新数据进行预测。

        Args:
            new_data_path (str, optional): 新数据文件的路径。如果为None，则使用配置中的测试数据。

        Returns:
            pd.DataFrame: 包含ID和预测簇标签的结果。
        """
        if not self.model or not self.feature_processor:
            raise RuntimeError("模型尚未训练，请先调用 train() 方法。")

        if new_data_path:
            X_test_scaled = self.feature_processor.transform(pd.read_csv(new_data_path))
            test_df = pd.read_csv(new_data_path)
        else:
            _, X_test_scaled, test_df = self._prepare_data()

        print("--- 步骤 4: 进行预测 ---")
        predictions = self.model.predict(X_test_scaled)

        id_col = self.config.data.ID_COLUMN
        result_df = pd.DataFrame({
            id_col: test_df[id_col],
            'cluster_id': predictions
        })

        # 保存结果
        output_path = os.path.join(self.config.paths.OUTPUT_DIR, "predictions", f"{self.model.name}_predictions.csv")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        result_df.to_csv(output_path, index=False)
        print(f"预测结果已保存至: {output_path}")

        return result_df

    def save_model(self, file_name: str):
        """保存训练好的模型和特征处理器。"""
        if not self.model or not self.feature_processor:
            raise RuntimeError("没有可保存的模型。")

        artifacts = {
            'model': self.model,
            'feature_processor': self.feature_processor,
            'config': self.config
        }

        path = os.path.join(self.config.paths.OUTPUT_DIR, "models", file_name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(artifacts, path)
        print(f"模型组件已保存至: {path}")

    @staticmethod
    def load_pipeline(file_path: str) -> 'FraudDetectionPipeline':
        """加载已保存的管道。"""
        artifacts = joblib.load(file_path)
        pipeline = FraudDetectionPipeline(artifacts['config'])
        pipeline.model = artifacts['model']
        pipeline.feature_processor = artifacts['feature_processor']
        print(f"管道已从 {file_path} 加载。")
        return pipeline

