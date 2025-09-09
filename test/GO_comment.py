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
from scipy import  sparse
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import torch.nn as nn

# 导入PerturbNet相关模块
from perturbnet.util import * 
from perturbnet.cinn.flow import * 
from perturbnet.genotypevae.genotypeVAE import *
from perturbnet.data_vae.vae import *
from perturbnet.cinn.flow_generate import SCVIZ_CheckNet2Net
# UMAP will be imported later when needed
from tqdm import tqdm
# ggplot not needed for this visualization

# 加载单细胞RNA测序数据（Norman数据集）
# H5AD格式是单细胞分析的标准数据格式
adata = ad.read_h5ad("/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/example_data/Norman_example.h5ad")

# 加载基因本体(GO)注释数据
# 这些数据用于CRISPRa/CRISPRi扰动的基因型VAE模型
path_data = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/sparse_gene_anno_matrix.npz"
data_npz = sparse.load_npz(path_data).toarray()  # 将稀疏矩阵转换为密集矩阵
path_geneanno = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/"
gene_data = np.load(os.path.join(path_geneanno, 'gene.npy'))  # 加载基因名称列表

# 首先查看GO注释数据库的基本信息
print(f"=== GO comment annotation database information ===")
print(f"GO comment annotation matrix shape: {data_npz.shape}")
print(f"Total gene number: {len(gene_data)}")
print(f"Total GO term number: {data_npz.shape[1]}")
print(f"First 10 genes example: {gene_data[:10]}")

# 处理特定基因的注释信息
indices_with_anno = []  # 存储有注释的基因索引
indices_lib = []        # 存储在库中找到的基因索引

# 原始脚本只分析两个特定基因
perturb_uni_original = np.array(["AHR", "ARID1A"])  # 原始目标扰动基因

# 可以选择更多基因进行分析
# 选项1：使用原始的两个基因
# perturb_uni = perturb_uni_original

# 选项2：从Norman数据集中获取所有扰动基因（取消注释下面的代码来使用）
perturb_genes_from_data = adata.obs['perturb_string'].unique()
perturb_genes_from_data = perturb_genes_from_data[perturb_genes_from_data != 'ctrl']  # 移除对照组
print(f"Norman dataset perturbation genes: {perturb_genes_from_data}")

# 提取单独的基因名（处理组合扰动格式）
individual_genes = set()
for perturb_combo in perturb_genes_from_data:
    if '/' in perturb_combo:
        genes_in_combo = perturb_combo.split('/')
        for gene in genes_in_combo:
            if gene != 'ctrl':  # 排除对照标记
                individual_genes.add(gene)
    else:
        if perturb_combo != 'ctrl':
            individual_genes.add(perturb_combo)

individual_genes = list(individual_genes)
print(f"Extracted individual genes from Norman dataset: {individual_genes[:20]}...")  # 显示前20个
print(f"Total unique individual genes: {len(individual_genes)}")

# 检查这些基因在GO数据库中是否存在
genes_in_go = []
for gene in individual_genes:
    if gene in gene_data:
        genes_in_go.append(gene)

print(f"Genes found in GO database: {len(genes_in_go)}/{len(individual_genes)}")
print(f"First 10 genes that exist in GO database: {genes_in_go[:10]}")

perturb_uni = np.array(genes_in_go[:20])  # 取前20个在GO数据库中存在的基因

# 选项3：随机选择一些在GO数据库中的基因（取消注释下面的代码来使用）
# import random
# random.seed(42)
# random_genes = random.sample(list(gene_data), min(20, len(gene_data)))
# perturb_uni = np.array(random_genes)

print(f"Analysis target genes: {perturb_uni}")
print(f"Target gene number: {len(perturb_uni)}")

# 遍历目标基因，找到它们在基因库中的位置
for i in range(perturb_uni.shape[0]):
    gene = perturb_uni[i]
    indice = np.where(gene_data == gene)[0]  # 查找基因在库中的索引
    
    if len(indice) != 0:  # 如果找到该基因
        indices_with_anno.append(i)
        indices_lib.append(indice[0])
        print(f"Find gene {gene} at position {indice[0]}")
    else:
        print(f"Warning: gene {gene} not found in GO comment annotation database")

print(f"Number of genes found in GO database: {len(indices_with_anno)}/{len(perturb_uni)}")

# 提取目标基因的one-hot编码注释向量
onehot_data = data_npz[indices_lib]
print(f"Extracted GO comment annotation data shape: {onehot_data.shape}")  # 打印注释数据的形状

# 创建训练集和测试集分割
# 按扰动类型进行分层采样，保持对照组分布
create_train_test_splits_by_key(adata,train_ratio = 0.8, add_key = "split_example", split_key = "perturb_string", 
                                control = ["ctrl"]  # 对照组标识
                                , random_seed=42)   # 设置随机种子确保可重复性

# 保存处理后的数据
adata.write_h5ad("/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/example_data/Norman_example.h5ad")

# 分离训练集和测试集
adata_train = adata[adata.obs.split_example == "train",:].copy()
adata_test = adata[adata.obs.split_example == "test",:].copy()

# 设置SCVI模型保存路径
import shutil
scvi_model_save_path = "./Norman_example/cellvae/"

# 如果目录已存在，删除它
if os.path.exists(scvi_model_save_path):
    try:
        shutil.rmtree(scvi_model_save_path)
        print(f"Removed existing directory: {scvi_model_save_path}")
    except Exception as e:
        print(f"Error removing directory: {e}")
        # 使用带时间戳的新路径
        import datetime
        current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        scvi_model_save_path = f"./Norman_example/cellvae_{current_time}/"
        print(f"Using new path: {scvi_model_save_path}")

# 创建目录
os.makedirs(scvi_model_save_path, exist_ok=True)

# 设置SCVI数据格式
# layer="counts"指定使用原始计数数据
scvi.data.setup_anndata(adata_train , layer = "counts")

# 创建SCVI变分自编码器模型
# n_latent=10: 潜在空间维度为10
scvi_model = scvi.model.SCVI(adata_train, n_latent = 10) 

# 训练模型
# n_epochs=500: 训练500个epoch
# frequency=20: 每20个epoch记录一次训练状态
scvi_model.train(n_epochs = 500,frequency = 20)

# 保存训练好的模型
scvi_model.save(scvi_model_save_path )

# 提取训练过程中的损失值
train_loss = np.array(scvi_model.history["elbo_train_set"])      # 训练集损失
valid_loss = np.array(scvi_model.history["elbo_test_set"])       # 验证集损失

# 将训练和验证损失合并为一个数组
trainvalid_loss = np.concatenate([train_loss.reshape([train_loss.shape[0], 1]), 
									  valid_loss.reshape([valid_loss.shape[0], 1])], axis = 1)

# 创建DataFrame用于绘图
trainvalid_loss_pd = pd.DataFrame(trainvalid_loss)
trainvalid_loss_pd.columns = ['train_loss', 'valid_loss']
trainvalid_loss_pd['Epoch'] = np.arange(train_loss.shape[0]) * 20  # 计算对应的epoch数

# 绘制损失曲线图
# 从第2个数据点开始绘制（跳过初始值）
newfig = trainvalid_loss_pd.iloc[1:,].set_index('Epoch').plot(figsize = [8,6 ], fontsize = 20).get_figure()
plt.title("Loss SCVI")  # 设置图表标题
plt.savefig("Loss_SCVI.png")  # 保存图片
print("Loss_SCVI.png saved")  # 打印保存成功信息

# 加载已训练的SCVI模型
scvi_model_save_path = "./Norman_example/cellvae/"
scvi.data.setup_anndata(adata_train, layer = "counts")
scvi_model = scvi.model.SCVI.load(scvi_model_save_path, adata_train, use_cuda = False)

# 设置设备（GPU或CPU）
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 加载预训练的基因型VAE模型
# 这个模型用于处理基因本体(GO)注释数据
path_genovae_model = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/model_params.pt"
model_genovae = GenotypeVAE().to(device)
model_genovae.load_state_dict(torch.load(path_genovae_model, map_location = device))
model_genovae.eval()  # 设置为评估模式

# 使用GenotypeVAE模型提取10维潜在表示
print("GO comment data 10 dim embedding...")
with torch.no_grad():
    # 将onehot数据转换为tensor并移到设备上
    onehot_tensor = torch.tensor(onehot_data, dtype=torch.float32).to(device)
    
    # 通过编码器获取潜在表示
    z_mean, z_logvar = model_genovae.encode(onehot_tensor)
    
    # 使用均值作为潜在表示（也可以使用采样的z）
    latent_embeddings = z_mean.cpu().numpy()
    
    print(f"extracted latent representation shape: {latent_embeddings.shape}")
    print(f"embedding dimension: {latent_embeddings.shape[1]}")

# 创建结果目录
os.makedirs("result", exist_ok=True)

# 保存10维嵌入数据
np.save("result/GO_embeddings_10d.npy", latent_embeddings)
print("10 dim embedding data saved as GO_embeddings_10d.npy")

# 导入可视化所需的库
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns

# 使用t-SNE进行降维可视化
print("Using t-SNE for dimension reduction...")
tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, latent_embeddings.shape[0]-1))
embeddings_2d_tsne = tsne.fit_transform(latent_embeddings)

# 使用PCA进行降维可视化（作为对比）
print("Using PCA for dimension reduction...")
pca = PCA(n_components=2, random_state=42)
embeddings_2d_pca = pca.fit_transform(latent_embeddings)

# 使用UMAP进行降维可视化
print("Using UMAP for dimension reduction...")
import umap.umap_ as umap_
umap_reducer = umap_.UMAP(n_components=2, random_state=42)
embeddings_2d_umap = umap_reducer.fit_transform(latent_embeddings)

# 创建可视化图表
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 创建基因标签用于着色
gene_labels = perturb_uni[indices_with_anno]

# t-SNE可视化
axes[0, 0].scatter(embeddings_2d_tsne[:, 0], embeddings_2d_tsne[:, 1], 
                   c=range(len(gene_labels)), cmap='viridis', s=100, alpha=0.7)
axes[0, 0].set_title('t-SNE: GO comment data 10 dim embedding', fontsize=14)
axes[0, 0].set_xlabel('t-SNE dimension 1')
axes[0, 0].set_ylabel('t-SNE dimension 2')

# 添加基因标签
for i, gene in enumerate(gene_labels):
    axes[0, 0].annotate(gene, (embeddings_2d_tsne[i, 0], embeddings_2d_tsne[i, 1]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=10)

# PCA可视化
axes[0, 1].scatter(embeddings_2d_pca[:, 0], embeddings_2d_pca[:, 1], 
                   c=range(len(gene_labels)), cmap='viridis', s=100, alpha=0.7)
axes[0, 1].set_title('PCA: GO comment data 10 dim embedding', fontsize=14)
axes[0, 1].set_xlabel(f'PC1 (explained variance: {pca.explained_variance_ratio_[0]:.2%})')
axes[0, 1].set_ylabel(f'PC2 (explained variance: {pca.explained_variance_ratio_[1]:.2%})')

# 添加基因标签
for i, gene in enumerate(gene_labels):
    axes[0, 1].annotate(gene, (embeddings_2d_pca[i, 0], embeddings_2d_pca[i, 1]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=10)

# UMAP可视化
axes[1, 0].scatter(embeddings_2d_umap[:, 0], embeddings_2d_umap[:, 1], 
                   c=range(len(gene_labels)), cmap='viridis', s=100, alpha=0.7)
axes[1, 0].set_title('UMAP: GO comment data 10 dim embedding', fontsize=14)
axes[1, 0].set_xlabel('UMAP dimension 1')
axes[1, 0].set_ylabel('UMAP dimension 2')

# 添加基因标签
for i, gene in enumerate(gene_labels):
    axes[1, 0].annotate(gene, (embeddings_2d_umap[i, 0], embeddings_2d_umap[i, 1]), 
                        xytext=(5, 5), textcoords='offset points', fontsize=10)

# 绘制10维嵌入的各维度分布
axes[1, 1].boxplot([latent_embeddings[:, i] for i in range(latent_embeddings.shape[1])], 
                   labels=[f'dimension{i+1}' for i in range(latent_embeddings.shape[1])])
axes[1, 1].set_title('10 dim latent representation distribution', fontsize=14)
axes[1, 1].set_xlabel('latent dimension')
axes[1, 1].set_ylabel('value')
axes[1, 1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('result/GO_embeddings_visualization.png', dpi=300, bbox_inches='tight')
print("visualization chart saved as GO_embeddings_visualization.png")

# 保存降维后的数据
np.save("result/GO_embeddings_2d_tsne.npy", embeddings_2d_tsne)
np.save("result/GO_embeddings_2d_pca.npy", embeddings_2d_pca)
np.save("result/GO_embeddings_2d_umap.npy", embeddings_2d_umap)

