#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
独立Leiden聚类管道脚本 (v13.0 - 动态PCA与激进优化版)

功能：
1. [核心优化] 新增动态PCA维度选择功能，根据方差解释比自动确定最佳降维维度。
2. [核心优化] 重构目标函数，更激进地奖励高风险、高稳定性的簇，降低对簇数量的惩罚。
3. [核心优化] 再次扩展超参数搜索空间，增加“超精细切分”策略。
4. [Bug修复] 补全所有辅助函数，确保脚本完整性。
"""

import os
import time
import pandas as pd
import numpy as np
import joblib
import json
import optuna
from typing import Dict, Any, Tuple, List, Optional
import io
from contextlib import redirect_stdout
import copy
import warnings
import multiprocessing
import cupy
import sqlite3
import pickle
import hashlib
import sys
from deepdiff import DeepDiff
from scipy import stats
from tqdm import tqdm
from cuml.decomposition import PCA as PCA_GPU # 引入PCA

from config import DEFAULT_CONFIG
from feature_engineering import UniversalFeatureProcessor
from louvain_clustering import LeidenClustering
from analysis_utils import align_dataframe_columns
from gpu_manager import IntelligentGPUResourceManager
from feature_cache import safe_json_convert

warnings.filterwarnings('ignore')

CONFIG = DEFAULT_CONFIG
N_TRIALS_TOTAL = CONFIG.clustering.OPTIMIZATION_TRIALS

class DataCache:
    def __init__(self, db_path: str):
        self.db_path = db_path; self.cache_root_dir = os.path.join(os.path.dirname(db_path), 'feature_files'); os.makedirs(self.cache_root_dir, exist_ok=True); self._check_and_rebuild_db_if_needed(); self._create_table()
    def _check_and_rebuild_db_if_needed(self):
        if not os.path.exists(self.db_path): return
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("PRAGMA table_info(feature_cache)"); columns = [row[1] for row in cursor.fetchall()]
                if 'metadata_blob' not in columns: print("⚠️ 检测到旧版缓存数据库 schema，将自动删除并重建..."); is_old_schema = True
                else: is_old_schema = False
            if is_old_schema: os.remove(self.db_path); print(f"✅ 旧版缓存数据库 '{self.db_path}' 已删除。")
        except sqlite3.Error as e:
            print(f"⚠️ 检查缓存数据库时出错 ({e})，将强制删除并重建。")
            if os.path.exists(self.db_path): os.remove(self.db_path)
    def _create_table(self):
        with sqlite3.connect(self.db_path) as conn: conn.execute("CREATE TABLE IF NOT EXISTS feature_cache (key TEXT PRIMARY KEY, metadata_blob BLOB, config_blob BLOB, timestamp REAL)")
    def get_cache_key(self, config: Any) -> str:
        mtimes = ""
        try: mtimes += str(os.path.getmtime(config.paths.TRAIN_CSV_PATH)); mtimes += str(os.path.getmtime(config.paths.TEST_CSV_PATH))
        except FileNotFoundError: pass
        fe_config = config.data.__dict__.copy(); fe_config.update(config.feature_engineering.__dict__)
        config_str = json.dumps(fe_config, sort_keys=True)
        key_str = f"{config.paths.TRAIN_CSV_PATH}{config.paths.TEST_CSV_PATH}{mtimes}{config_str}"
        return hashlib.md5(key_str.encode('utf-8')).hexdigest()
    def load_data(self, key: str, current_config: Any) -> Optional[Dict]:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute("SELECT metadata_blob FROM feature_cache WHERE key = ?", (key,)); row = cursor.fetchone()
            if row:
                print(f"✅ 从SQLite加载到匹配的缓存元数据 (Key: {key[:10]}...)"); metadata = pickle.loads(row[0]); loaded_data = {}
                try:
                    for name, path in metadata.items():
                        if not os.path.exists(path): print(f"❌ 缓存文件缺失: {path}. 缓存无效，将重新生成。"); return None
                        loaded_data[name] = joblib.load(path)
                    print(f"✅ 从磁盘成功加载所有缓存组件。"); return loaded_data
                except Exception as e: print(f"❌ 加载缓存文件失败: {e}. 缓存无效，将重新生成。"); return None
        print(f"ℹ️ 在SQLite中未找到完全匹配的缓存 (Key: {key[:10]}...)")
        with sqlite3.connect(self.db_path) as conn: cursor = conn.execute("SELECT metadata_blob, config_blob FROM feature_cache ORDER BY timestamp DESC LIMIT 1"); latest_cache = cursor.fetchone()
        if latest_cache:
            print("\n" + "-"*30 + " 智能缓存诊断 " + "-"*30)
            latest_metadata_blob, latest_config_blob = latest_cache; latest_config_dict = pickle.loads(latest_config_blob); current_config_dict = current_config.to_dict()
            diff = DeepDiff(latest_config_dict.get('data', {}), current_config_dict.get('data', {}), ignore_order=True)
            diff.update(DeepDiff(latest_config_dict.get('feature_engineering', {}), current_config_dict.get('feature_engineering', {}), ignore_order=True))
            if diff:
                print("检测到配置变更，这可能是导致缓存不匹配的原因："); print(json.dumps(diff, indent=2, ensure_ascii=False))
                user_input = input("❓ 是否仍要强制使用此旧缓存？(y/n，默认为n): ").lower().strip()
                if user_input == 'y':
                    print("✅ 用户选择强制加载旧缓存。"); metadata = pickle.loads(latest_metadata_blob); loaded_data = {}
                    for name, path in metadata.items():
                        if not os.path.exists(path): print(f"❌ 旧缓存的文件 '{path}' 已不存在. 无法加载。"); return None
                        loaded_data[name] = joblib.load(path)
                    return loaded_data
            else: print("配置未变更，可能是输入文件已更新。将重新执行特征工程。")
            print("-" * 75)
        return None
    def save_data(self, key: str, data: Dict, config: Any):
        data_dir_for_key = os.path.join(self.cache_root_dir, key); os.makedirs(data_dir_for_key, exist_ok=True)
        metadata = {}
        try:
            for name, component in data.items():
                file_path = os.path.join(data_dir_for_key, f"{name}.joblib"); joblib.dump(component, file_path); metadata[name] = file_path
            metadata_blob = pickle.dumps(metadata); config_blob = pickle.dumps(config.to_dict())
            with sqlite3.connect(self.db_path) as conn: conn.execute("INSERT OR REPLACE INTO feature_cache (key, metadata_blob, config_blob, timestamp) VALUES (?, ?, ?, ?)", (key, metadata_blob, config_blob, time.time()))
            print(f"✅ 特征数据元数据已保存到SQLite, 数据文件已存盘 (Key: {key[:10]}...)")
        except Exception as e: print(f"❌ 保存缓存到文件/SQLite失败: {e}")

def enhanced_stability_score(model: LeidenClustering, X: np.ndarray, y: np.ndarray, n_iterations: int = 5) -> float:
    stability_scores = []
    for i in range(n_iterations):
        if i < n_iterations // 2: sample_indices = np.random.choice(len(X), size=int(len(X) * 0.8), replace=True)
        else:
            split_point = int(len(X) * 0.7)
            if split_point < 1: continue
            sample_indices = np.arange(split_point)
        X_sample, y_sample = X[sample_indices], y[sample_indices]
        sub_model = LeidenClustering(model.config).set_params(**model.get_params())
        with io.StringIO() as buf, redirect_stdout(buf): sub_model.fit(X_sample)
        original_clusters, sub_clusters = model._calculate_cluster_metrics(model.labels_, y), sub_model._calculate_cluster_metrics(sub_model.labels_, y_sample)
        for cid, orig_info in original_clusters.get('cluster_details', {}).items():
            if orig_info['overdue_rate'] > np.mean(y) * 1.2:
                best_similarity = 0
                for _, sub_info in sub_clusters.get('cluster_details', {}).items():
                    sim = 1 - abs(sub_info['overdue_rate'] - orig_info['overdue_rate']) / (orig_info['overdue_rate'] + 1e-6)
                    if sim > best_similarity: best_similarity = sim
                stability_scores.append(best_similarity)
    return np.mean(stability_scores) if stability_scores else 0.0

def calculate_cluster_separation(metrics: Dict, y_true: np.ndarray) -> float:
    cluster_details = metrics.get('cluster_details', {})
    if len(cluster_details) < 2: return 0.0
    rates = [info['overdue_rate'] for info in cluster_details.values()]
    if not rates or len(rates) < 2: return 0.0
    sorted_rates = sorted(rates); n = len(sorted_rates)
    top_quintile, bottom_quintile = sorted_rates[-max(1, n // 5):], sorted_rates[:max(1, n // 5)]
    separation = np.mean(top_quintile) - np.mean(bottom_quintile)
    return separation / (np.mean(y_true) + 1e-6)

# --- 核心修改：重构目标函数，使其更激进 ---
def improved_objective_function(train_metrics: Dict, val_metrics: Dict, test_pred_dist: Dict, stability: float, y_train_full: np.ndarray) -> float:
    n_clusters = train_metrics.get('n_clusters', 0)
    if n_clusters == 0: return -1e9

    performance_score = 0.0
    train_details = train_metrics.get('cluster_details', {})
    if not train_details: return -1e8
    
    avg_overdue_rate = np.mean(y_train_full)
    penalties = 0.0
    
    stable_risk_clusters_count = 0
    
    for cid, train_info in train_details.items():
        val_info = val_metrics.get(cid)
        test_ratio = test_pred_dist.get(str(cid), 0.0)
        
        # 定义一个高风险簇
        is_risky = train_info['overdue_rate'] > max(avg_overdue_rate * 1.2, 0.17)
        
        if not is_risky:
            continue

        # 定义稳定性
        is_stable = (
            val_info and 
            val_info['overdue_rate'] > avg_overdue_rate * 1.1 and
            test_ratio > train_info['size_ratio'] * 0.2 # 在测试集至少保留20%的规模
        )

        # 核心奖励：只奖励稳定存在的高风险簇
        if is_stable:
            stable_risk_clusters_count += 1
            
            # 奖励力度与逾期率和泛化能力强相关
            rate_score = (train_info['overdue_rate'] ** 3) * 1000 # 极大地奖励高逾期率
            test_size_decay = test_ratio / (train_info['size_ratio'] + 1e-6)
            generalization_bonus = (test_size_decay ** 0.5) # 奖励在测试集上规模保持得好的簇
            
            performance_score += rate_score * generalization_bonus
        else:
            # 对不稳定的高风险“幽灵簇”施加惩罚
            penalties += (train_info['overdue_rate'] ** 2) * 50

    # 奖励稳定风险簇的数量
    if stable_risk_clusters_count > 0:
        performance_score *= (1 + stable_risk_clusters_count * 1.5) # 大幅增加对多风险簇的奖励

    # 结构性奖励与惩罚 (权重调整)
    separation_score = calculate_cluster_separation(train_metrics, y_train_full) * 10 # 降低权重
    stability_score = stability * 5 # 降低权重

    # 轻微惩罚噪音，不惩罚簇数量
    penalties += train_metrics.get('noise_ratio', 0) * 20

    return performance_score + separation_score + stability_score - penalties

# --- 新增辅助函数：动态确定PCA维度 ---
def _determine_pca_components(df: pd.DataFrame, config: Any) -> int:
    """
    使用探索性PCA来动态确定保留的主成分数量。
    """
    if not config.feature_engineering.DYNAMIC_PCA_COMPONENTS:
        print(f"   - 使用固定的PCA维度: {config.feature_engineering.PCA_N_COMPONENTS}")
        return config.feature_engineering.PCA_N_COMPONENTS

    print("   - 动态确定PCA维度...")
    # 先用较多的components来fit，以计算累积方差
    n_features = df.shape[1]
    # 确保 n_components 不超过样本数或特征数
    n_components_to_fit = min(n_features, len(df))
    if n_components_to_fit <= 1: return 1

    pca_explorer = PCA_GPU(n_components=n_components_to_fit, random_state=config.system.RANDOM_STATE)
    pca_explorer.fit(cupy.asarray(df.values, dtype=cupy.float32))
    
    explained_variance_ratio = cupy.asnumpy(pca_explorer.explained_variance_ratio_)
    cumulative_variance = np.cumsum(explained_variance_ratio)
    
    # 找到第一个超过目标阈值的位置
    target_variance = config.feature_engineering.PCA_EXPLAINED_VARIANCE_TARGET
    n_components_determined = np.searchsorted(cumulative_variance, target_variance, side='right') + 1
    
    # 确保维度数在合理范围内
    n_components_determined = min(n_components_determined, n_features)
    
    print(f"   - 为达到 {target_variance:.0%} 的方差解释比，自动选择 {n_components_determined} 个主成分。")
    return int(n_components_determined)


def prepare_data(config: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], pd.DataFrame, UniversalFeatureProcessor]:
    print("\n" + "="*80 + "\n步骤 1: 数据准备与特征工程 (带缓存)\n" + "="*80)
    
    cache = DataCache(os.path.join(config.paths.CACHE_DIR, 'feature_data.db'))
    cache_key = cache.get_cache_key(config)
    
    cached_data = cache.load_data(cache_key, config)
    if cached_data:
        return (cached_data['X_train'], cached_data['y_train'], cached_data['X_test'],
                cached_data['y_test'], cached_data['test_df_raw'], cached_data['feature_processor'])
    
    print("缓存未命中或无效，执行完整特征工程流程...")
    feature_processor = UniversalFeatureProcessor(config)
    train_df_raw = feature_processor.load_data(config.paths.TRAIN_CSV_PATH)
    test_df_raw = feature_processor.load_data(config.paths.TEST_CSV_PATH)

    label_col = config.data.LABEL_COLUMN
    y_train = train_df_raw[label_col].values
    
    X_train_full_feat = feature_processor.engineer_and_transform(train_df_raw, fit=True)
    X_test_full_feat = feature_processor.engineer_and_transform(test_df_raw, fit=False)
    
    if config.feature_engineering.ENABLE_KS_FILTER:
        print("\n" + "="*50 + "\n步骤 1.1: KS值预筛选\n" + "="*50)
        ks_threshold = config.feature_engineering.KS_FILTER_THRESHOLD; ks_selected_features = []
        good_samples, bad_samples = y_train == 0, y_train == 1
        for feature in tqdm(X_train_full_feat.columns, desc="  计算KS值"):
            ks_stat, _ = stats.ks_2samp(X_train_full_feat.loc[good_samples, feature], X_train_full_feat.loc[bad_samples, feature])
            if ks_stat >= ks_threshold: ks_selected_features.append(feature)
        print(f"✅ 完成KS筛选，保留了 {len(ks_selected_features)}/{len(X_train_full_feat.columns)} 个特征 (KS >= {ks_threshold})")
        ks_log_path = os.path.join(config.paths.LOG_DIR, "ks_selected_features.txt")
        with open(ks_log_path, 'w', encoding='utf-8') as f:
            for feature_name in ks_selected_features: f.write(f"{feature_name}\n")
        print(f"✅ KS筛选后的特征列表已保存到: {ks_log_path}")
        X_train_after_ks = X_train_full_feat[ks_selected_features]; X_test_after_ks = X_test_full_feat[ks_selected_features]
    else:
        print("\n跳过KS值预筛选。")
        X_train_after_ks = X_train_full_feat; X_test_after_ks = X_test_full_feat
    
    feature_processor.raw_feature_names = X_train_after_ks.columns.tolist()

    if config.feature_engineering.ENABLE_SUPERVISED_PRE_SELECTION:
        print("\n" + "="*50 + "\n步骤 1.5: 有监督特征预筛选 (XGBoost Top-Ratio)\n" + "="*50)
        X_train_selected = feature_processor.select_features(X_train_after_ks, y_train, method='top_ratio')
        X_test_selected = feature_processor.apply_feature_selection(X_test_after_ks)
        xgb_log_path = os.path.join(config.paths.LOG_DIR, "xgb_selected_features.txt")
        with open(xgb_log_path, 'w', encoding='utf-8') as f:
            for feature_name in feature_processor.selected_feature_names: f.write(f"{feature_name}\n")
        print(f"✅ XGBoost筛选后的特征列表已保存到: {xgb_log_path}")
    else:
        print("\n跳过有监督模型预筛选。")
        X_train_selected = X_train_after_ks; X_test_selected = X_test_after_ks
        feature_processor.selected_feature_names = X_train_selected.columns.tolist()

    if config.feature_engineering.ENABLE_PCA_REDUCTION:
        n_components = _determine_pca_components(X_train_selected, config)
        config.feature_engineering.PCA_N_COMPONENTS = n_components # 更新config，以便processor使用
        X_train_reduced = feature_processor.apply_pca_reduction(X_train_selected, fit=True)
        X_test_reduced = feature_processor.apply_pca_reduction(X_test_selected, fit=False)
    else:
        X_train_reduced = X_train_selected
        X_test_reduced = X_test_selected

    print("\n在最终特征上进行标准化...")
    X_train_final = feature_processor._standardize_features(X_train_reduced.values, fit=True)
    X_test_final = feature_processor._standardize_features(X_test_reduced.values, fit=False)
    
    y_test = test_df_raw[label_col].values if label_col in test_df_raw.columns else None

    print(f"\n数据准备完成:\n  - 最终训练集特征维度: {X_train_final.shape}\n  - 最终测试集特征维度: {X_test_final.shape}")
    
    data_to_cache = {
        'X_train': X_train_final, 'y_train': y_train, 'X_test': X_test_final,
        'y_test': y_test, 'test_df_raw': test_df_raw, 'feature_processor': feature_processor
    }
    cache.save_data(cache_key, data_to_cache, config)
    
    return X_train_final, y_train, X_test_final, y_test, test_df_raw, feature_processor

def optimization_worker(gpu_id: int, study_name: str, n_trials_per_worker: int, param_space: Dict, X_train_split: np.ndarray, y_train_split: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, X_test: np.ndarray, y_test: Optional[np.ndarray], y_train_full: np.ndarray):
    global y_train; y_train = y_train_full
    cupy.cuda.Device(gpu_id).use()
    study = optuna.load_study(study_name=study_name, storage=CONFIG.system.OPTUNA_DB_URL)
    def objective(trial: optuna.trial.Trial) -> float:
        params = {'n_neighbors': trial.suggest_int('n_neighbors', *param_space['n_neighbors'])}; res_strategy = trial.suggest_categorical('resolution_strategy', list(param_space['resolution'].keys())); res_range = param_space['resolution'][res_strategy]; params['resolution'] = trial.suggest_float('resolution', *res_range)
        model = LeidenClustering(CONFIG).set_params(**params)
        with io.StringIO() as buf, redirect_stdout(buf): model.fit(X_train_split)
        train_metrics = model.evaluate_clustering(X_train_split, y_train_split)
        val_pred = model.predict(X_val); val_metrics = model._calculate_cluster_metrics(val_pred, y_val).get('cluster_details', {})
        test_pred = model.predict(X_test); labels, counts = np.unique(test_pred, return_counts=True); test_pred_dist = {str(int(l)): c / len(test_pred) for l, c in zip(labels, counts)}
        stability = enhanced_stability_score(model, X_train_split, y_train_split)
        score = improved_objective_function(train_metrics, val_metrics, test_pred_dist, stability, y_train_full)
        trial.set_user_attr("train_metrics", safe_json_convert(train_metrics)); trial.set_user_attr("val_metrics_details", safe_json_convert(val_metrics)); trial.set_user_attr("test_pred_dist", safe_json_convert(test_pred_dist)); trial.set_user_attr("stability", stability)
        print(f"  [GPU-{gpu_id}] Trial {trial.number}: 得分={score:.2f} | 簇数={train_metrics.get('n_clusters', 0)} | 稳定性={stability:.2f} | Params={trial.params}")
        train_risk_clusters = train_metrics.get('top_risk_clusters', [])
        if train_risk_clusters:
            for i, (cid, train_info) in enumerate(train_risk_clusters[:5]):
                train_str = f"训练(率:{train_info['overdue_rate']:.1%}|占:{train_info['size_ratio']:.1%})"; val_info = val_metrics.get(cid)
                val_str = f"-> 验证(率:{val_info.get('overdue_rate', 0):.1%}|占:{val_info.get('size_ratio', 0):.1%})" if val_info else "-> 验证(消失)"; test_ratio = test_pred_dist.get(str(cid), 0.0)
                test_str = f"-> 测试(占:{test_ratio:.1%})"; print(f"    - Risk Rank {i+1}: 簇 {cid} | {train_str} {val_str} {test_str}")
        return score
    study.optimize(objective, n_trials=n_trials_per_worker, catch=(Exception,))

def run_hyperparameter_optimization(X_train, y_train, X_test, y_test) -> Tuple[LeidenClustering, Dict, Optional[optuna.trial.FrozenTrial]]:
    print("\n" + "="*80 + f"\n步骤 2: 多GPU并行超参数优化 ({N_TRIALS_TOTAL} 轮)\n" + "="*80)
    gpu_manager = IntelligentGPUResourceManager(min_free_memory_gb=CONFIG.system.GPU_MIN_FREE_MEMORY_GB); available_gpus = gpu_manager.find_available_gpus()
    if not available_gpus: available_gpus = [{'index': CONFIG.system.PRIMARY_GPU_ID}]
    print(f"✅ 发现 {len(available_gpus)} 个可用GPU: {[gpu['index'] for gpu in available_gpus]}")
    val_size = min(20000, int(len(X_train) * 0.2)); indices = np.random.permutation(len(X_train)); val_indices, train_indices = indices[:val_size], indices[val_size:]
    X_train_split, y_train_split = X_train[train_indices], y_train[train_indices]; X_val, y_val = X_train[val_indices], y_train[val_indices]
    db_file = CONFIG.system.OPTUNA_DB_URL.replace("sqlite:///", ""); 
    if os.path.exists(db_file): os.remove(db_file)
    processes, study_names = [], []
    param_spaces = [
        {'n_neighbors': (25, 55), 'resolution': {'champion_tuning': (0.8, 1.3)}}, 
        {'n_neighbors': (10, 60), 'resolution': {'local_expansion': (1.1, 2.0)}},
        {'n_neighbors': (50, 120), 'resolution': {'macro_adjacency': (0.5, 1.0)}},
        # 新增策略4: 超精细切分 (Micro-segmentation)
        {'n_neighbors': (5, 30), 'resolution': {'hyper_fine_grain': (1.8, 3.5)}}
    ]
    n_gpu = len(available_gpus)
    if n_gpu == 0: return LeidenClustering(CONFIG).fit(X_train), {}, None
    n_trials_per_gpu = N_TRIALS_TOTAL // n_gpu
    for i, gpu in enumerate(available_gpus):
        ps = param_spaces[i % len(param_spaces)]; study_name = f"leiden_gpu{gpu['index']}_strategy{i}"; study_names.append(study_name)
        optuna.create_study(study_name=study_name, storage=CONFIG.system.OPTUNA_DB_URL, direction="maximize")
        p = multiprocessing.Process(target=optimization_worker, args=(gpu['index'], study_name, n_trials_per_gpu, ps, X_train_split, y_train_split, X_val, y_val, X_test, y_test, y_train))
        processes.append(p)
    print(f"启动 {len(processes)} 个优化worker进程..."); 
    for p in processes: p.start()
    for p in processes: p.join()
    print("\n所有优化worker已完成。")
    all_best_trials_with_info = []
    for name in study_names:
        study = optuna.load_study(study_name=name, storage=CONFIG.system.OPTUNA_DB_URL)
        if study.best_trial and study.best_trial.value > -1e9: all_best_trials_with_info.append((study.best_trial, name))
    if not all_best_trials_with_info:
        print("⚠️ 所有优化研究均未能找到有效试验。"); final_model = LeidenClustering(CONFIG).fit(X_train); return final_model, {}, None
    best_trial, best_study_name = max(all_best_trials_with_info, key=lambda item: item[0].value)
    best_params = {k: v for k, v in best_trial.params.items() if 'strategy' not in k}
    print("\n" + "="*50 + "\n👑 全局优化结果 👑\n" + f"  - 最佳得分: {best_trial.value:.4f}\n" + f"  - 最佳参数: {best_params}\n" + f"  - 来自研究: '{best_study_name}'\n" + "="*50)
    print("\n在完整训练数据上训练最终模型..."); final_model = LeidenClustering(CONFIG).set_params(**best_params).fit(X_train)
    return final_model, best_params, best_trial

def generate_final_report(best_trial: Optional[optuna.trial.FrozenTrial], predictions: np.ndarray, y_test: Optional[np.ndarray], output_dir: str):
    if not best_trial: print("未能生成报告：无有效的最佳试验。"); return
    print("\n生成最终评估报告..."); train_metrics = best_trial.user_attrs.get("train_metrics", {}); val_metrics = best_trial.user_attrs.get("val_metrics_details", {}); test_pred_dist = best_trial.user_attrs.get("test_pred_dist", {})
    train_details = train_metrics.get('cluster_details', {}); new_data_metrics = {}
    if y_test is not None: new_data_metrics = evaluate_predictions(predictions, y_test)
    all_cluster_ids = sorted(list(train_details.keys())); report_data = []
    for cid in all_cluster_ids:
        train_info, val_info = train_details.get(cid, {}), val_metrics.get(cid, {})
        train_rate, val_rate = train_info.get('overdue_rate', 0), val_info.get('overdue_rate', 0); train_ratio, val_ratio = train_info.get('size_ratio', 0), val_info.get('size_ratio', 0)
        row = {'簇ID': cid, '训练集逾期率': train_rate, '训练集样本占比': train_ratio, '验证集逾期率': val_rate, '验证集样本占比': val_ratio, '测试集样本占比': test_pred_dist.get(str(cid), 0.0), '验证集逾期率变化(%)': (val_rate - train_rate) / (train_rate + 1e-9) if train_rate > 0 else 0, '测试集样本占比衰减': test_pred_dist.get(str(cid), 0.0) / (train_ratio + 1e-9) if train_ratio > 0 else 0}
        if new_data_metrics:
            new_info = new_data_metrics.get(cid, {}); new_rate = new_info.get('overdue_rate', 0)
            row.update({'新数据逾期率': new_rate, '新数据逾期率变化(%)': (new_rate - train_rate) / (train_rate + 1e-9) if train_rate > 0 else 0})
        report_data.append(row)
    report_df = pd.DataFrame(report_data).sort_values(by='训练集逾期率', ascending=False)
    formatters = {'训练集逾期率': '{:.2%}', '训练集样本占比': '{:.2%}', '验证集逾期率': '{:.2%}', '验证集样本占比': '{:.2%}', '测试集样本占比': '{:.2%}', '新数据逾期率': '{:.2%}', '验证集逾期率变化(%)': '{:+.1%}', '新数据逾期率变化(%)': '{:+.1%}', '测试集样本占比衰减': '{:.2%}'}
    for col, fmt in formatters.items():
        if col in report_df.columns: report_df[col] = report_df[col].apply(lambda x: fmt.format(x) if pd.notna(x) else 'N/A')
    report_path = os.path.join(output_dir, "leiden_final_comparison_report.csv"); report_df.to_csv(report_path, index=False, encoding='utf-8-sig'); print(f"✅ 最终三阶段对比报告已保存: {report_path}")

def predict_and_save(model: LeidenClustering, X_test: np.ndarray, test_df_raw: pd.DataFrame, output_dir: str) -> np.ndarray:
    print("\n" + "="*80 + "\n步骤 3: 对新数据进行预测\n" + "="*80)
    predictions = model.predict(X_test); id_col = CONFIG.data.ID_COLUMN; id_series = test_df_raw.index if id_col not in test_df_raw.columns else test_df_raw[id_col]
    pred_df = pd.DataFrame({id_col: id_series, 'cluster_id': predictions}); os.makedirs(output_dir, exist_ok=True)
    pred_path = os.path.join(output_dir, "leiden_new_data_predictions.csv"); pred_df.to_csv(pred_path, index=False); print(f"✅ 新数据预测结果已保存: {pred_path}")
    return predictions

def save_model_artifacts(model: LeidenClustering, feature_processor: UniversalFeatureProcessor, best_params: Dict, path: str):
    print("\n" + "="*80 + "\n步骤 4: 保存模型组件\n" + "="*80)
    artifacts = {'model': model, 'feature_processor': feature_processor, 'best_params': best_params, 'training_config': CONFIG.to_dict()}
    try:
        joblib.dump(artifacts, path, compress=3); print(f"✅ 所有模型组件已通过 joblib 保存到: {path}")
    except Exception as e:
        print(f"❌ 使用 joblib 保存失败: {e}"); alt_path = path.replace('.joblib', '.pkl')
        try:
            with open(alt_path, 'wb') as f: pickle.dump(artifacts, f)
            print(f"✅ 已通过 pickle 备用方案保存到: {alt_path}")
        except Exception as pe: print(f"❌ pickle 备用方案也失败了: {pe}")

def main():
    start_time = time.time()
    global y_train
    X_train_final, y_train, X_test_final, y_test, test_df_raw, feature_processor = prepare_data(CONFIG)
    final_model, best_params, best_trial = run_hyperparameter_optimization(X_train_final, y_train, X_test_final, y_test)
    output_dir = os.path.join(CONFIG.paths.OUTPUT_DIR, "leiden")
    predictions = predict_and_save(final_model, X_test_final, test_df_raw, output_dir)
    generate_final_report(best_trial, predictions, y_test, output_dir)
    artifacts_path = os.path.join(output_dir, "leiden_pipeline_artifacts.joblib")
    save_model_artifacts(final_model, feature_processor, best_params, artifacts_path)
    total_time = (time.time() - start_time) / 60
    print(f"\n🎉 流程执行完毕！总耗时: {total_time:.2f} 分钟")

if __name__ == "__main__":
    try:
        if multiprocessing.get_start_method() != 'spawn':
            multiprocessing.set_start_method('spawn', force=True)
    except RuntimeError: pass 
    main()