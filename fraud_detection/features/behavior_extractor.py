#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
行为特征提取器模块
优化：1) 修复pandas Series比较bug 2) cupy优化数值计算 3) 内存优化
"""

import pandas as pd
import numpy as np
import cupy
import gc
from typing import Optional
from config import EnhancedConfig

class BehaviorFeatureExtractor:
    """行为特征提取器（cupy优化版）"""
    
    def __init__(self, config: EnhancedConfig):
        self.config = config
    
    def extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取时间行为特征（基于实际数据列）"""
        # BUG FIX: Menggunakan getattr untuk penanganan atribut yang aman
        if not getattr(self.config.feature_engineering, 'ENABLE_TIME_FEATURES', False):
            return pd.DataFrame()
        
        time_col = self.config.data.TIME_COLUMN
        if time_col not in df.columns:
            print(f"⚠️ 时间列 {time_col} 不存在")
            return pd.DataFrame()
        
        print("🔄 提取时间行为特征...")
        
        time_features = pd.DataFrame()
        
        # Cek apakah sudah ada fitur waktu yang diproses sebelumnya
        existing_time_cols = [col for col in df.columns if col.startswith('申请时间_')]
        if existing_time_cols:
            print(f"   发现预处理时间特征: {existing_time_cols}")
            for col in existing_time_cols:
                if col in df.columns:
                    time_features[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # Jika tidak ada fitur yang telah diproses sebelumnya, ekstrak dari kolom waktu asli
        if time_features.empty:
            time_series = pd.to_datetime(df[time_col], errors='coerce')
            feature_types = self.config.feature_engineering.TIME_FEATURE_TYPES
            
            if 'hour' in feature_types:
                time_features['apply_hour'] = time_series.dt.hour
            
            if 'day_of_week' in feature_types:
                time_features['apply_day_of_week'] = time_series.dt.dayofweek
            
            if 'is_weekend' in feature_types:
                time_features['is_weekend'] = (time_series.dt.dayofweek >= 5).astype(int)
            
            if 'is_night' in feature_types:
                night_start, night_end = self.config.feature_engineering.NIGHT_HOURS
                hour = time_series.dt.hour
                is_night = ((hour >= night_start) | (hour <= night_end)).astype(int)
                time_features['is_night_apply'] = is_night
            
            if 'time_period' in feature_types:
                hour = time_series.dt.hour
                # Menggunakan LabelEncoder untuk menghindari dependensi sklearn penuh di worker
                from sklearn.preprocessing import LabelEncoder
                period_encoder = LabelEncoder()
                time_period = pd.cut(hour, bins=[0, 6, 12, 18, 24], 
                                   labels=['凌晨', '上午', '下午', '晚上'], include_lowest=True, right=False)
                time_features['time_period'] = period_encoder.fit_transform(time_period.astype(str))
        
        print(f"   ✅ 时间特征提取完成: {time_features.shape}")
        return time_features
    
    def extract_address_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取地址行为特征（内存优化）"""
        if not getattr(self.config.feature_engineering, 'ENABLE_ADDRESS_FEATURES', False):
            return pd.DataFrame()
        
        print("🔄 提取地址行为特征...")
        
        address_features = pd.DataFrame()
        address_cols = [col for col in self.config.feature_engineering.ADDRESS_COLUMNS 
                       if col in df.columns]
        
        if not address_cols:
            print("   ⚠️ 未找到地址列")
            return pd.DataFrame()
        
        main_address_cols = ['company_address', 'id_card_address', 'live_address']
        detail_address_cols = [col for col in address_cols if any(main in col for main in main_address_cols)]
        
        for col in detail_address_cols[:20]:  # Batasi jumlah kolom yang diproses
            if col in df.columns:
                address_text = df[col].fillna('').astype(str)
                address_features[f'{col}_length'] = address_text.str.len()
                address_features[f'{col}_is_empty'] = (address_text == '').astype(int)
                del address_text
                gc.collect()
        
        print(f"   ✅ 地址特征提取完成: {address_features.shape}")
        return address_features
    
    def extract_consistency_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """提取地址一致性特征（修复pandas Series比较bug + cupy优化）"""
        print("🔄 提取地址一致性特征...")
        
        consistency_features = pd.DataFrame()
        
        # Menggunakan fitur konsistensi yang sudah ada dari data
        existing_consistency_cols = ['地址_省份一致性', '地址_城市一致性']
        for col in existing_consistency_cols:
            if col in df.columns:
                consistency_features[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        address_levels = ['省', '市', '区/县']
        address_types = ['company_address', 'id_card_address', 'live_address']
        
        for level in address_levels:
            level_cols = [f'{addr_type}_{level}' for addr_type in address_types]
            existing_level_cols = [col for col in level_cols if col in df.columns]
            
            if len(existing_level_cols) >= 2:
                try:
                    level_values = [df[col].fillna('').astype(str).values for col in existing_level_cols]
                    
                    # Menggunakan cupy untuk perhitungan konsistensi
                    gpu_hashes = [cupy.asarray([hash(v) for v in val]) for val in level_values]
                    
                    consistency_scores = []
                    for i in range(len(gpu_hashes)):
                        for j in range(i + 1, len(gpu_hashes)):
                            consistency_gpu = (gpu_hashes[i] == gpu_hashes[j]).astype(cupy.float32)
                            consistency_scores.append(cupy.asnumpy(consistency_gpu))
                    
                    if consistency_scores:
                        avg_consistency = np.mean(consistency_scores, axis=0)
                        consistency_features[f'地址_{level}_一致性'] = avg_consistency
                    
                    del gpu_hashes, consistency_scores
                    gc.collect()
                
                except Exception as e:
                    print(f"   ⚠️ 地址层级 {level} 一致性计算失败: {e}")
                    continue

        if not consistency_features.empty:
            try:
                features_gpu = cupy.asarray(consistency_features.values)
                total_consistency_gpu = cupy.sum(features_gpu, axis=1)
                consistency_features['address_total_consistency'] = cupy.asnumpy(total_consistency_gpu)
                del features_gpu, total_consistency_gpu
                gc.collect()
            except Exception as e:
                print(f"   ⚠️ 综合一致性计算失败: {e}")
        
        print(f"   ✅ 一致性特征提取完成: {consistency_features.shape}")
        return consistency_features