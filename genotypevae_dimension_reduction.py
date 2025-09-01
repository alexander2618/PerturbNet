#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GenotypeVAE数据降维和可视化脚本
专门用于将15988维GO注释数据降维到10维潜在空间并进行可视化
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy import sparse
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from umap import UMAP
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 导入GenotypeVAE模型
from perturbnet.genotypevae.genotypeVAE import GenotypeVAE

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class GenotypeVAEDimensionReduction:
    """
    GenotypeVAE数据降维和可视化类
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = None
        self.data_npz = None
        self.gene_data = None
        self.embeddings = None
        self.gene_indices = None
        
    def load_data_and_model(self, path_data, path_geneanno, model_path):
        """
        加载GO注释数据和GenotypeVAE模型
        """
        print("=== 加载数据和模型 ===")
        
        # 加载GO注释数据
        print("1. 加载GO注释数据...")
        self.data_npz = sparse.load_npz(path_data).toarray()
        self.gene_data = np.load(os.path.join(path_geneanno, 'gene.npy'))
        print(f"   GO注释数据形状: {self.data_npz.shape}")
        print(f"   基因数量: {len(self.gene_data)}")
        
        # 加载GenotypeVAE模型
        print("2. 加载GenotypeVAE模型...")
        self.model = GenotypeVAE().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        print("   模型加载完成")
        
        return self.data_npz, self.gene_data
    
    def extract_latent_embeddings(self, sample_size=None):
        """
        提取潜在空间嵌入（15988维 → 10维）
        """
        print("\n=== 提取潜在空间嵌入 ===")
        
        if sample_size is None:
            sample_size = len(self.data_npz)
        
        # 随机采样数据
        self.gene_indices = np.random.choice(len(self.data_npz), sample_size, replace=False)
        sample_data = torch.tensor(self.data_npz[self.gene_indices], dtype=torch.float).to(self.device)
        
        # 通过编码器获取10维潜在表示
        with torch.no_grad():
            self.model.eval()
            _, _, _, embeddings = self.model(sample_data)
            self.embeddings = embeddings.cpu().numpy()
        
        print(f"原始数据维度: {sample_data.shape[1]} (GO注释维度)")
        print(f"降维后维度: {self.embeddings.shape[1]} (潜在空间维度)")
        print(f"压缩比: {sample_data.shape[1] / self.embeddings.shape[1]:.1f}:1")
        
        return self.embeddings, self.gene_indices
    
    def visualize_latent_space_2d(self, method='umap', save_path=None):
        """
        将10维潜在空间降维到2维进行可视化
        """
        print(f"\n=== {method.upper()} 2D可视化 ===")
        
        if self.embeddings is None:
            print("请先提取潜在嵌入")
            return
        
        # 选择降维方法
        if method.lower() == 'pca':
            reducer = PCA(n_components=2, random_state=42)
            coords = reducer.fit_transform(self.embeddings)
            title = f"PCA降维可视化 (解释方差: {reducer.explained_variance_ratio_.sum():.3f})"
            xlabel, ylabel = 'PCA 1', 'PCA 2'
            
        elif method.lower() == 'tsne':
            reducer = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
            coords = reducer.fit_transform(self.embeddings)
            title = "t-SNE降维可视化"
            xlabel, ylabel = 't-SNE 1', 't-SNE 2'
            
        elif method.lower() == 'umap':
            reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
            coords = reducer.fit_transform(self.embeddings)
            title = "UMAP降维可视化"
            xlabel, ylabel = 'UMAP 1', 'UMAP 2'
            
        else:
            print(f"不支持的方法: {method}，使用UMAP")
            reducer = UMAP(n_components=2, random_state=42)
            coords = reducer.fit_transform(self.embeddings)
            title = "UMAP降维可视化"
            xlabel, ylabel = 'UMAP 1', 'UMAP 2'
        
        # 绘制散点图
        plt.figure(figsize=(12, 10))
        
        # 主散点图
        scatter = plt.scatter(coords[:, 0], coords[:, 1], alpha=0.6, s=30, c='steelblue', edgecolors='white', linewidth=0.5)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel(xlabel, fontsize=14)
        plt.ylabel(ylabel, fontsize=14)
        plt.grid(True, alpha=0.3)
        
        # 添加统计信息
        plt.text(0.02, 0.98, f'样本数: {len(coords)}', transform=plt.gca().transAxes, 
                fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存: {save_path}")
        
        plt.show()
        return coords
    
    def visualize_latent_space_3d(self, method='pca', save_path=None):
        """
        将10维潜在空间降维到3维进行可视化
        """
        print(f"\n=== {method.upper()} 3D可视化 ===")
        
        if self.embeddings is None:
            print("请先提取潜在嵌入")
            return
        
        # 选择降维方法
        if method.lower() == 'pca':
            reducer = PCA(n_components=3, random_state=42)
            coords = reducer.fit_transform(self.embeddings)
            title = f"PCA 3D可视化 (解释方差: {reducer.explained_variance_ratio_.sum():.3f})"
            
        elif method.lower() == 'umap':
            reducer = UMAP(n_components=3, random_state=42, n_neighbors=15, min_dist=0.1)
            coords = reducer.fit_transform(self.embeddings)
            title = "UMAP 3D可视化"
            
        else:
            print(f"不支持的方法: {method}，使用PCA")
            reducer = PCA(n_components=3, random_state=42)
            coords = reducer.fit_transform(self.embeddings)
            title = "PCA 3D可视化"
        
        # 创建3D图
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        scatter = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], 
                           alpha=0.6, s=30, c='steelblue', edgecolors='white', linewidth=0.5)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel(f'{method.upper()} 1', fontsize=14)
        ax.set_ylabel(f'{method.upper()} 2', fontsize=14)
        ax.set_zlabel(f'{method.upper()} 3', fontsize=14)
        
        # 添加统计信息
        ax.text2D(0.02, 0.98, f'样本数: {len(coords)}', transform=ax.transAxes, 
                 fontsize=12, verticalalignment='top', 
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存: {save_path}")
        
        plt.show()
        return coords
    
    def analyze_latent_dimensions(self, save_path=None):
        """
        分析10维潜在空间的各个维度
        """
        print("\n=== 潜在空间维度分析 ===")
        
        if self.embeddings is None:
            print("请先提取潜在嵌入")
            return
        
        n_dims = self.embeddings.shape[1]
        
        # 创建子图
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        axes = axes.flatten()
        
        # 计算每个维度的统计信息
        means = np.mean(self.embeddings, axis=0)
        stds = np.std(self.embeddings, axis=0)
        
        for i in range(n_dims):
            # 绘制直方图
            axes[i].hist(self.embeddings[:, i], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].axvline(means[i], color='red', linestyle='--', alpha=0.8, label=f'均值: {means[i]:.3f}')
            axes[i].set_xlabel(f'维度 {i+1}')
            axes[i].set_ylabel('频次')
            axes[i].set_title(f'维度 {i+1} (μ={means[i]:.3f}, σ={stds[i]:.3f})')
            axes[i].legend(fontsize=8)
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存: {save_path}")
        
        plt.show()
        
        # 打印统计信息
        print(f"\n潜在空间统计信息:")
        print(f"{'维度':<6} {'均值':<10} {'标准差':<10} {'最小值':<10} {'最大值':<10}")
        print("-" * 50)
        for i in range(n_dims):
            print(f"{i+1:<6} {means[i]:<10.3f} {stds[i]:<10.3f} {np.min(self.embeddings[:, i]):<10.3f} {np.max(self.embeddings[:, i]):<10.3f}")
    
    def cluster_analysis(self, n_clusters=5, save_path=None):
        """
        对10维潜在空间进行聚类分析
        """
        print(f"\n=== 聚类分析 (K={n_clusters}) ===")
        
        if self.embeddings is None:
            print("请先提取潜在嵌入")
            return
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(self.embeddings)
        
        # 计算轮廓系数
        silhouette_avg = silhouette_score(self.embeddings, cluster_labels)
        print(f"平均轮廓系数: {silhouette_avg:.3f}")
        
        # 使用PCA降维到2D进行可视化
        pca = PCA(n_components=2, random_state=42)
        coords_2d = pca.fit_transform(self.embeddings)
        
        # 绘制聚类结果
        plt.figure(figsize=(12, 10))
        
        # 创建颜色映射
        colors = plt.cm.Set3(np.linspace(0, 1, n_clusters))
        
        for i in range(n_clusters):
            mask = cluster_labels == i
            plt.scatter(coords_2d[mask, 0], coords_2d[mask, 1], 
                       c=[colors[i]], alpha=0.7, s=30, label=f'聚类 {i+1}')
        
        # 绘制聚类中心
        centers_2d = pca.transform(kmeans.cluster_centers_)
        plt.scatter(centers_2d[:, 0], centers_2d[:, 1], 
                   c='red', s=200, marker='x', linewidths=3, label='聚类中心')
        
        plt.title(f'潜在空间聚类分析 (K={n_clusters}, 轮廓系数={silhouette_avg:.3f})', fontsize=16, fontweight='bold')
        plt.xlabel('PCA 1', fontsize=14)
        plt.ylabel('PCA 2', fontsize=14)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存: {save_path}")
        
        plt.show()
        
        return cluster_labels, silhouette_avg
    
    def compare_dimension_reduction_methods(self, save_path=None):
        """
        比较不同降维方法的效果
        """
        print("\n=== 降维方法比较 ===")
        
        if self.embeddings is None:
            print("请先提取潜在嵌入")
            return
        
        # 定义降维方法
        methods = ['pca', 'tsne', 'umap']
        method_names = ['PCA', 't-SNE', 'UMAP']
        
        # 创建子图
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for i, (method, name) in enumerate(zip(methods, method_names)):
            # 执行降维
            if method == 'pca':
                reducer = PCA(n_components=2, random_state=42)
                coords = reducer.fit_transform(self.embeddings)
                title = f"{name} (解释方差: {reducer.explained_variance_ratio_.sum():.3f})"
            elif method == 'tsne':
                reducer = TSNE(n_components=2, random_state=42, perplexity=30)
                coords = reducer.fit_transform(self.embeddings)
                title = name
            elif method == 'umap':
                reducer = UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
                coords = reducer.fit_transform(self.embeddings)
                title = name
            
            # 绘制散点图
            axes[i].scatter(coords[:, 0], coords[:, 1], alpha=0.6, s=20, c='steelblue')
            axes[i].set_title(title, fontsize=14, fontweight='bold')
            axes[i].set_xlabel(f'{name} 1')
            axes[i].set_ylabel(f'{name} 2')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图片已保存: {save_path}")
        
        plt.show()

def main():
    """
    主函数 - 执行完整的降维和可视化流程
    """
    print("=== GenotypeVAE数据降维和可视化 ===")
    
    # 初始化
    visualizer = GenotypeVAEDimensionReduction()
    
    # 数据路径（请根据实际情况修改）
    path_data = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/sparse_gene_anno_matrix.npz"
    path_geneanno = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/"
    model_path = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/model_params.pt"
    
    # 1. 加载数据和模型
    data_npz, gene_data = visualizer.load_data_and_model(path_data, path_geneanno, model_path)
    
    # 2. 提取10维潜在嵌入
    embeddings, gene_indices = visualizer.extract_latent_embeddings(sample_size=2000)
    
    # 3. 2D可视化
    print("\n" + "="*50)
    print("2D可视化")
    print("="*50)
    visualizer.visualize_latent_space_2d(method='umap', save_path='genotypevae_umap_2d.png')
    visualizer.visualize_latent_space_2d(method='pca', save_path='genotypevae_pca_2d.png')
    visualizer.visualize_latent_space_2d(method='tsne', save_path='genotypevae_tsne_2d.png')

if __name__ == "__main__":
    main()
