#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GenotypeVAE模型数据可视化脚本
用于单独分析和可视化GenotypeVAE模型训练出的数据
"""

import sys
import os
import pickle
from scipy import sparse
import scanpy as sc
import anndata as ad
from anndata import AnnData
import scvi
import pandas as pd
import numpy as np
from scipy import sparse
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.nn as nn
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# 导入PerturbNet相关模块
from perturbnet.util import * 
from perturbnet.cinn.flow import * 
from perturbnet.genotypevae.genotypeVAE import *
from perturbnet.data_vae.vae import *
from perturbnet.cinn.flow_generate import SCVIZ_CheckNet2Net
from umap import umap
from tqdm import tqdm
from ggplot import *

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class GenotypeVAEVisualizer:
    """
    GenotypeVAE模型数据可视化类
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.data_npz = None
        self.gene_data = None
        self.embeddings = None
        
    def load_data(self, path_data, path_geneanno):
        """
        加载GO注释数据
        """
        print("正在加载GO注释数据...")
        
        # 加载稀疏矩阵数据
        self.data_npz = sparse.load_npz(path_data).toarray()
        print(f"GO注释数据形状: {self.data_npz.shape}")
        
        # 加载基因名称
        self.gene_data = np.load(os.path.join(path_geneanno, 'gene.npy'))
        print(f"基因数量: {len(self.gene_data)}")
        
        return self.data_npz, self.gene_data
    
    def load_model(self, model_path):
        """
        加载预训练的GenotypeVAE模型
        """
        print("正在加载GenotypeVAE模型...")
        
        self.model = GenotypeVAE().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        print("模型加载完成")
        return self.model
    
    def extract_embeddings(self, sample_size=1000):
        """
        提取潜在空间嵌入
        """
        print("正在提取潜在空间嵌入...")
        
        # 随机采样数据
        if sample_size > len(self.data_npz):
            sample_size = len(self.data_npz)
        
        indices = np.random.choice(len(self.data_npz), sample_size, replace=False)
        sample_data = torch.tensor(self.data_npz[indices], dtype=torch.float).to(self.device)
        
        # 获取潜在表示
        with torch.no_grad():
            self.model.eval()
            _, _, _, embeddings = self.model(sample_data)
            self.embeddings = embeddings.cpu().numpy()
        
        print(f"嵌入数据形状: {self.embeddings.shape}")
        return self.embeddings, indices
    
    def visualize_latent_space(self, method='umap', n_components=2, save_path=None):
        """
        可视化潜在空间
        """
        if self.embeddings is None:
            print("请先提取嵌入数据")
            return
        
        print(f"正在使用{method.upper()}进行降维可视化...")
        
        if method.lower() == 'pca':
            reducer = PCA(n_components=n_components)
            coords = reducer.fit_transform(self.embeddings)
            title = f"PCA降维可视化 (解释方差: {reducer.explained_variance_ratio_.sum():.3f})"
        elif method.lower() == 'tsne':
            reducer = TSNE(n_components=n_components, random_state=42, perplexity=30)
            coords = reducer.fit_transform(self.embeddings)
            title = "t-SNE降维可视化"
        elif method.lower() == 'umap':
            reducer = UMAP(n_components=n_components, random_state=42, n_neighbors=15, min_dist=0.1)
            coords = reducer.fit_transform(self.embeddings)
            title = "UMAP降维可视化"
        else:
            print("不支持的方法，使用UMAP")
            reducer = UMAP(n_components=n_components, random_state=42)
            coords = reducer.fit_transform(self.embeddings)
            title = "UMAP降维可视化"
        
        # 绘制散点图
        plt.figure(figsize=(10, 8))
        plt.scatter(coords[:, 0], coords[:, 1], alpha=0.6, s=20)
        plt.title(title, fontsize=16)
        plt.xlabel(f'{method.upper()} 1', fontsize=14)
        plt.ylabel(f'{method.upper()} 2', fontsize=14)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存到: {save_path}")
        
        plt.show()
        return coords
    
    def analyze_reconstruction_quality(self, sample_size=100):
        """
        分析重建质量
        """
        print("正在分析重建质量...")
        
        # 随机采样数据
        if sample_size > len(self.data_npz):
            sample_size = len(self.data_npz)
        
        indices = np.random.choice(len(self.data_npz), sample_size, replace=False)
        original_data = self.data_npz[indices]
        sample_data = torch.tensor(original_data, dtype=torch.float).to(self.device)
        
        # 获取重建数据
        with torch.no_grad():
            self.model.eval()
            reconstructed, _, _, _ = self.model(sample_data)
            reconstructed = reconstructed.cpu().numpy()
        
        # 计算重建误差
        mse = mean_squared_error(original_data.flatten(), reconstructed.flatten())
        r2 = r2_score(original_data.flatten(), reconstructed.flatten())
        
        print(f"均方误差 (MSE): {mse:.6f}")
        print(f"决定系数 (R²): {r2:.6f}")
        
        # 可视化重建质量
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 原始数据vs重建数据散点图
        axes[0, 0].scatter(original_data.flatten(), reconstructed.flatten(), alpha=0.5, s=1)
        axes[0, 0].plot([0, 1], [0, 1], 'r--', lw=2)
        axes[0, 0].set_xlabel('原始数据')
        axes[0, 0].set_ylabel('重建数据')
        axes[0, 0].set_title(f'重建质量 (R² = {r2:.3f})')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 重建误差分布
        error = original_data.flatten() - reconstructed.flatten()
        axes[0, 1].hist(error, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 1].set_xlabel('重建误差')
        axes[0, 1].set_ylabel('频次')
        axes[0, 1].set_title(f'重建误差分布 (MSE = {mse:.6f})')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 原始数据分布
        axes[1, 0].hist(original_data.flatten(), bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[1, 0].set_xlabel('原始数据值')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].set_title('原始数据分布')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 重建数据分布
        axes[1, 1].hist(reconstructed.flatten(), bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
        axes[1, 1].set_xlabel('重建数据值')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].set_title('重建数据分布')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('genotypevae_reconstruction_quality.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return mse, r2
    
    def visualize_latent_distribution(self, save_path=None):
        """
        可视化潜在空间分布
        """
        if self.embeddings is None:
            print("请先提取嵌入数据")
            return
        
        print("正在可视化潜在空间分布...")
        
        n_components = self.embeddings.shape[1]
        
        # 创建子图
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        for i in range(n_components):
            axes[i].hist(self.embeddings[:, i], bins=30, alpha=0.7, color='steelblue', edgecolor='black')
            axes[i].set_xlabel(f'潜在维度 {i+1}')
            axes[i].set_ylabel('频次')
            axes[i].set_title(f'维度 {i+1} 分布')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存到: {save_path}")
        
        plt.show()
        
        # 计算潜在空间统计信息
        print("\n潜在空间统计信息:")
        print(f"均值: {np.mean(self.embeddings, axis=0)}")
        print(f"标准差: {np.std(self.embeddings, axis=0)}")
        print(f"最小值: {np.min(self.embeddings, axis=0)}")
        print(f"最大值: {np.max(self.embeddings, axis=0)}")
    
    def analyze_gene_annotations(self, target_genes=None, save_path=None):
        """
        分析特定基因的GO注释
        """
        if target_genes is None:
            # 随机选择一些基因进行分析
            target_genes = np.random.choice(self.gene_data, 10, replace=False)
        
        print(f"正在分析基因: {target_genes}")
        
        # 找到目标基因的索引
        gene_indices = []
        for gene in target_genes:
            idx = np.where(self.gene_data == gene)[0]
            if len(idx) > 0:
                gene_indices.append(idx[0])
        
        if not gene_indices:
            print("未找到目标基因")
            return
        
        # 提取目标基因的注释数据
        gene_annotations = self.data_npz[gene_indices]
        
        # 计算注释的稀疏性
        sparsity = 1 - np.mean(gene_annotations > 0)
        print(f"GO注释稀疏性: {sparsity:.3f}")
        
        # 可视化基因注释模式
        plt.figure(figsize=(12, 8))
        
        # 热图显示基因注释
        sns.heatmap(gene_annotations, 
                   xticklabels=False, 
                   yticklabels=target_genes[:len(gene_indices)],
                   cmap='YlOrRd',
                   cbar_kws={'label': 'GO注释强度'})
        
        plt.title('基因GO注释模式')
        plt.xlabel('GO术语')
        plt.ylabel('基因')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存到: {save_path}")
        
        plt.show()
        
        return gene_annotations
    
    def generate_synthetic_embeddings(self, n_samples=100):
        """
        生成合成潜在表示
        """
        print(f"正在生成{n_samples}个合成潜在表示...")
        
        # 从标准正态分布采样
        synthetic_z = torch.randn(n_samples, 10).to(self.device)
        
        # 通过解码器生成数据
        with torch.no_grad():
            self.model.eval()
            synthetic_data = self.model.decode(synthetic_z)
            synthetic_data = synthetic_data.cpu().numpy()
        
        print(f"合成数据形状: {synthetic_data.shape}")
        return synthetic_data, synthetic_z.cpu().numpy()
    
    def compare_real_vs_synthetic(self, n_samples=100, save_path=None):
        """
        比较真实数据和合成数据
        """
        print("正在比较真实数据和合成数据...")
        
        # 获取真实数据样本
        real_indices = np.random.choice(len(self.data_npz), n_samples, replace=False)
        real_data = self.data_npz[real_indices]
        
        # 生成合成数据
        synthetic_data, _ = self.generate_synthetic_embeddings(n_samples)
        
        # 可视化比较
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 数据分布比较
        axes[0, 0].hist(real_data.flatten(), bins=50, alpha=0.7, label='真实数据', color='blue')
        axes[0, 0].hist(synthetic_data.flatten(), bins=50, alpha=0.7, label='合成数据', color='red')
        axes[0, 0].set_xlabel('数据值')
        axes[0, 0].set_ylabel('频次')
        axes[0, 0].set_title('数据分布比较')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 稀疏性比较
        real_sparsity = 1 - np.mean(real_data > 0)
        synthetic_sparsity = 1 - np.mean(synthetic_data > 0)
        
        axes[0, 1].bar(['真实数据', '合成数据'], [real_sparsity, synthetic_sparsity], 
                      color=['blue', 'red'], alpha=0.7)
        axes[0, 1].set_ylabel('稀疏性')
        axes[0, 1].set_title('稀疏性比较')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 均值比较
        real_mean = np.mean(real_data, axis=1)
        synthetic_mean = np.mean(synthetic_data, axis=1)
        
        axes[1, 0].hist(real_mean, bins=30, alpha=0.7, label='真实数据', color='blue')
        axes[1, 0].hist(synthetic_mean, bins=30, alpha=0.7, label='合成数据', color='red')
        axes[1, 0].set_xlabel('样本均值')
        axes[1, 0].set_ylabel('频次')
        axes[1, 0].set_title('样本均值分布比较')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 方差比较
        real_var = np.var(real_data, axis=1)
        synthetic_var = np.var(synthetic_data, axis=1)
        
        axes[1, 1].hist(real_var, bins=30, alpha=0.7, label='真实数据', color='blue')
        axes[1, 1].hist(synthetic_var, bins=30, alpha=0.7, label='合成数据', color='red')
        axes[1, 1].set_xlabel('样本方差')
        axes[1, 1].set_ylabel('频次')
        axes[1, 1].set_title('样本方差分布比较')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存到: {save_path}")
        
        plt.show()
        
        print(f"真实数据稀疏性: {real_sparsity:.3f}")
        print(f"合成数据稀疏性: {synthetic_sparsity:.3f}")
        print(f"真实数据均值: {np.mean(real_data):.6f}")
        print(f"合成数据均值: {np.mean(synthetic_data):.6f}")

def main():
    """
    主函数
    """
    print("=== GenotypeVAE模型数据可视化 ===")
    
    # 初始化可视化器
    visualizer = GenotypeVAEVisualizer()
    
    # 数据路径（请根据实际情况修改）
    path_data = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/sparse_gene_anno_matrix.npz"
    path_geneanno = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/"
    model_path = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/model_params.pt"
    
    # 加载数据
    data_npz, gene_data = visualizer.load_data(path_data, path_geneanno)
    
    # 加载模型
    model = visualizer.load_model(model_path)
    
    # 提取嵌入
    embeddings, indices = visualizer.extract_embeddings(sample_size=2000)
    
    # 1. 潜在空间可视化
    print("\n1. 潜在空间可视化")
    visualizer.visualize_latent_space(method='umap', save_path='genotypevae_latent_space_umap.png')
    visualizer.visualize_latent_space(method='pca', save_path='genotypevae_latent_space_pca.png')
    visualizer.visualize_latent_space(method='tsne', save_path='genotypevae_latent_space_tsne.png')
    
    # 2. 潜在空间分布分析
    print("\n2. 潜在空间分布分析")
    visualizer.visualize_latent_distribution(save_path='genotypevae_latent_distribution.png')
    
    # 3. 重建质量分析
    print("\n3. 重建质量分析")
    mse, r2 = visualizer.analyze_reconstruction_quality(sample_size=200)
    
    # 4. 基因注释分析
    print("\n4. 基因注释分析")
    target_genes = ["AHR", "ARID1A", "FOXL2", "ZNF318", "GATA1"]
    visualizer.analyze_gene_annotations(target_genes, save_path='genotypevae_gene_annotations.png')
    
    # 5. 真实vs合成数据比较
    print("\n5. 真实vs合成数据比较")
    visualizer.compare_real_vs_synthetic(n_samples=200, save_path='genotypevae_real_vs_synthetic.png')
    
    print("\n=== 可视化完成 ===")
    print("所有图片已保存到当前目录")
        

if __name__ == "__main__":
    main()
