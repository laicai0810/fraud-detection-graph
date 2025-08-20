#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析工具模块（精简版）
"""

import pandas as pd
from typing import Tuple

def align_dataframe_columns(train_df: pd.DataFrame, oot_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """对齐训练集和OOT集的列"""
    train_cols = set(train_df.columns)
    oot_cols = set(oot_df.columns)
    
    # Menemukan kolom label yang ada di train_df untuk dikecualikan dari kolom umum
    label_cols_to_exclude = {'label', 'Label', 'target', 'Target', 'is_overdue', 'overdue', 'y', 'Y', '是否逾期'}
    label_in_train = list(train_cols.intersection(label_cols_to_exclude))
    
    # Kolom umum adalah irisan dari kedua set, dikurangi kolom label
    common_cols = list(train_cols & oot_cols - set(label_in_train))
    
    # Kolom akhir untuk train_df adalah kolom umum ditambah kolom labelnya
    # Menggunakan dict.fromkeys untuk menjaga urutan dan menghapus duplikat
    train_final_cols = list(dict.fromkeys(common_cols + label_in_train))
    
    # Kolom akhir untuk oot_df hanya kolom umum
    oot_final_cols = common_cols
    
    train_df_aligned = train_df[train_final_cols].copy()
    oot_df_aligned = oot_df[oot_final_cols].copy()
    
    print(f"列对齐完成: 共同列数={len(common_cols)}")
    
    return train_df_aligned, oot_df_aligned