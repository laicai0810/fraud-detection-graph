#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU资源管理模块 - 智能GPU内存管理优化版 (v2 - 可序列化)
"""

import subprocess
import os
import cupy
from typing import List, Dict, Optional
import threading
import gc

class IntelligentGPUResourceManager:
    """智能GPU资源管理器"""
    
    def __init__(self, min_free_memory_gb: float = 8.0, safety_margin: float = 0.3):
        """
        初始化智能GPU资源管理器
        
        Args:
            min_free_memory_gb: 最小可用显存要求(GB)
            safety_margin: 安全边际比例
        """
        self.min_free_memory_gb = min_free_memory_gb
        self._lock = threading.Lock()
        
        print(f"🚀 智能GPU资源管理器初始化完成")
        print(f"   最小可用内存: {min_free_memory_gb}GB")
    
    def get_gpu_info(self) -> List[Dict]:
        """获取所有GPU的详细信息"""
        gpu_info = []
        try:
            num_devices = cupy.cuda.runtime.getDeviceCount()
            for i in range(num_devices):
                with cupy.cuda.Device(i):
                    props = cupy.cuda.runtime.getDeviceProperties(i)
                    free_mem, total_mem = cupy.cuda.runtime.memGetInfo()
                    gpu_info.append({
                        'index': i,
                        'name': props['name'].decode(),
                        'memory_total': total_mem // (1024*1024),
                        'memory_free': free_mem // (1024*1024),
                        'memory_used': (total_mem - free_mem) // (1024*1024),
                        'cuda_free_bytes': free_mem,
                        'cuda_total_bytes': total_mem
                    })
        except Exception as e:
            print(f"❌ CuPy获取GPU信息失败: {e}")
        return gpu_info
    
    def _get_gpu_score(self, gpu: Dict) -> float:
        """计算单个GPU的综合性能得分。"""
        total_memory = gpu.get('memory_total', 1)
        if total_memory == 0: return -1.0
        return gpu.get('memory_free', 0) / total_memory

    def find_available_gpus(self, required_memory_gb: Optional[float] = None) -> List[Dict]:
        """查找所有满足内存要求的可用GPU，并按性能排序。"""
        with self._lock:
            all_gpus = self.get_gpu_info()
            if not all_gpus: return []

            req_mem_gb = required_memory_gb if required_memory_gb is not None else self.min_free_memory_gb
            req_bytes = int(req_mem_gb * 1024 * 1024 * 1024)

            available_gpus = [gpu for gpu in all_gpus if gpu.get('cuda_free_bytes', 0) >= req_bytes]
            return sorted(available_gpus, key=self._get_gpu_score, reverse=True)

    def cleanup_gpu_memory(self, gpu_id: int) -> bool:
        """清理GPU内存"""
        try:
            with cupy.cuda.Device(gpu_id):
                gc.collect()
                cupy.get_default_memory_pool().free_all_blocks()
                cupy.get_default_pinned_memory_pool().free_all_blocks()
                return True
        except Exception as e:
            print(f"⚠️ 清理GPU {gpu_id} 内存失败: {e}")
            return False

    def print_gpu_status(self):
        """打印所有GPU的状态"""
        gpu_info = self.get_gpu_info()
        print("\n" + "="*80 + "\nGPU 资源状态监控\n" + "="*80)
        print(f"{'GPU':<4} {'名称':<25} {'显存使用':<20} {'状态':<10}")
        print("-"*80)
        
        for gpu in gpu_info:
            memory_usage = f"{gpu['memory_used']/1024:.1f}GB / {gpu['memory_total']/1024:.1f}GB"
            free_gb = gpu['memory_free'] / 1024
            status = "✅ 可用" if free_gb >= self.min_free_memory_gb else "❌ 不可用"
            print(f"{gpu['index']:<4} {gpu['name']:<25} {memory_usage:<20} {status}")
        
        print("="*80)

    # --- 核心修复：实现自定义序列化 ---
    def __getstate__(self):
        """在序列化时被调用，排除不可序列化的_lock属性。"""
        state = self.__dict__.copy()
        del state['_lock']
        return state

    def __setstate__(self, state):
        """在反序列化时被调用，重新创建_lock属性。"""
        self.__dict__.update(state)
        self._lock = threading.Lock()
    # ------------------------------------