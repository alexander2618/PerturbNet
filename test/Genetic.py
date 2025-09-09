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
from umap import umap
from tqdm import tqdm
from ggplot import *

# 加载单细胞RNA测序数据（Norman数据集）
# H5AD格式是单细胞分析的标准数据格式
adata = ad.read_h5ad("/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/example_data/Norman_example.h5ad")

# 加载基因本体(GO)注释数据
# 这些数据用于CRISPRa/CRISPRi扰动的基因型VAE模型
path_data = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/sparse_gene_anno_matrix.npz"
data_npz = sparse.load_npz(path_data).toarray()  # 将稀疏矩阵转换为密集矩阵
path_geneanno = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/"
gene_data = np.load(os.path.join(path_geneanno, 'gene.npy'))  # 加载基因名称列表

# 处理特定基因的注释信息
indices_with_anno = []  # 存储有注释的基因索引
indices_lib = []        # 存储在库中找到的基因索引
perturb_uni = np.array(["AHR", "ARID1A"])  # 目标扰动基因

# 遍历目标基因，找到它们在基因库中的位置
for i in range(perturb_uni.shape[0]):
    gene = perturb_uni[i]
    indice = np.where(gene_data == gene)[0]  # 查找基因在库中的索引
    
    if len(indice) != 0:  # 如果找到该基因
        indices_with_anno.append(i)
        indices_lib.append(indice[0])

# 提取目标基因的one-hot编码注释向量
onehot_data = data_npz[indices_lib]
print(onehot_data.shape)  # 打印注释数据的形状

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
scvi_model_save_path = "./Norman_example/cellvae/"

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

# 准备条件嵌入数据
# 为CINN（条件可逆神经网络）准备扰动嵌入和one-hot编码数据
cond_stage_data, embeddings, perturbToEmbed= prepare_embeddings_cinn(adata_train,
                                                                     perturbation_key = "perturb_string", 
                                                                     trt_key = "ordered_all_trt", 
                                                                     embed_key = "ordered_all_onehot")

# 设置CINN模型保存路径
path_cinn_model_save = "./Norman_example/cinn/"

# 设置随机种子确保可重复性
torch.manual_seed(42)

# 创建条件平面耦合流模型
# 这是CINN的核心组件，用于学习潜在空间的条件分布
flow_model = ConditionalFlatCouplingFlow(conditioning_dim=10,      # 条件维度
                                         embedding_dim=10,          # 嵌入维度
                                         conditioning_depth=2,      # 条件网络深度
                                         n_flows=20,               # 流层数量
                                         in_channels=10,           # 输入通道数
                                         hidden_dim=1024,          # 隐藏层维度
                                         hidden_depth=2,           # 隐藏层深度
                                         activation="none",        # 激活函数
                                        conditioner_use_bn=True)    # 使用批归一化

# 创建Net2Net流模型
# 结合SCVI模型和基因型VAE模型的条件生成模型
model_c = Net2NetFlow_scVIGenoFlow( configured_flow=flow_model,
                                    cond_stage_data=cond_stage_data,
                                    model_con=model_genovae,
                                    scvi_model = scvi_model,
                                    perturbToOnehotLib = perturbToEmbed,
                                    oneHotData = embeddings)
    
    
# 训练CINN模型
model_c.to(device = device)
model_c.train(n_epochs = 45, batch_size = 128, lr = 4.5e-6)  # 训练45个epoch，学习率4.5e-6

# 保存训练好的模型
model_c.save(path_cinn_model_save)

# 加载训练过程中的损失数据
train_loss = np.load(path_cinn_model_save + 'train_loss.npy')
valid_loss = np.load(path_cinn_model_save +'test_loss.npy')

# 合并训练和验证损失用于可视化
trainvalid_loss = np.concatenate([train_loss.reshape([train_loss.shape[0], 1]), 
									  valid_loss.reshape([valid_loss.shape[0], 1])], axis = 1)
trainvalid_loss_pd = pd.DataFrame(trainvalid_loss)
trainvalid_loss_pd.columns = ['train_loss', 'valid_loss']
trainvalid_loss_pd['Epoch'] = list(range(trainvalid_loss_pd.shape[0]))

# 加载训练时间并转换为分钟
train_time = np.load(path_cinn_model_save  + 'training_time.npy')
train_time = round(train_time/60.0, 1)

# 绘制CINN训练损失曲线
newfig = trainvalid_loss_pd.set_index('Epoch').plot(figsize = [8,6 ], fontsize = 20).get_figure()
plt.title("Minutes: " + str(train_time))
plt.savefig("Loss_CINN.png")


# 重新加载训练好的CINN模型用于预测
path_cinn_model_save = "./Norman_example/cinn/"
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 重新创建流模型结构
flow_model = ConditionalFlatCouplingFlow(conditioning_dim=10,
                                         embedding_dim=10,
                                         conditioning_depth=2,
                                         n_flows=20,
                                         in_channels=10,
                                         hidden_dim=1024,
                                         hidden_depth=2,
                                         activation="none",
                                        conditioner_use_bn=True)

# 重新创建Net2Net流模型
model_c = Net2NetFlow_scVIGenoFlow( configured_flow=flow_model,
                                    cond_stage_data=cond_stage_data,
                                    model_con=model_genovae,
                                    scvi_model = scvi_model,
                                    perturbToOnehotLib = perturbToEmbed,
                                    oneHotData = embeddings)

# 加载训练好的模型参数
model_c.load(path_cinn_model_save)
model_c.to(device = device)

# 设置测试数据格式并获取潜在表示
scvi.data.setup_anndata(adata_test, layer = "counts")
Zsample_test = scvi_model.get_latent_representation(adata = adata_test, give_mean = False)

# 设置模型为评估模式
model_c.eval()

# 创建预测模型
scvi_model_de = scvi_predictive_z(scvi_model)  # 创建SCVI解码器
perturbnet_model = SCVIZ_CheckNet2Net(model_c, device, scvi_model_de)  # 创建PerturbNet预测模型

# 获取训练数据的库大小潜在表示
Lsample_obs = scvi_model.get_latent_library_size(adata = adata_train, give_mean = False)

# 选择未见过的扰动进行预测
unseen_pert = "FOXL2/ZNF318"  # 目标扰动基因组合
pert_idx = np.where(adata_test.uns["ordered_all_trt"] == unseen_pert)[0][0]  # 找到扰动索引
unseen_pert_embed = adata_test.uns["ordered_all_onehot"][pert_idx]  # 获取扰动的one-hot编码

# 生成预测细胞
n_cells = 200  # 生成200个细胞
trt_input_onehot = np.tile(unseen_pert_embed, (n_cells, 1))  # 复制扰动编码

# 通过基因型VAE获取扰动嵌入
_, _, _, embdata_torch =  model_c.model_con(torch.tensor(trt_input_onehot).float().to(device))
pert_embed = embdata_torch.cpu().detach().numpy()

# 随机选择库大小样本
Lsample_idx = np.random.choice(range(Lsample_obs.shape[0]), n_cells, replace=True)
library_trt_latent =Lsample_obs[Lsample_idx]

# 使用PerturbNet模型生成预测数据
predict_latent, predict_data = perturbnet_model.sample_data(pert_embed, library_trt_latent)

# 获取真实数据用于比较
real_latent = Zsample_test[np.where(adata_test.obs.perturb_string  == unseen_pert)[0]]
real_data = adata_test.layers["counts"].A[np.where(adata_test.obs.perturb_string  == unseen_pert)[0]]

# 合并预测和真实数据用于UMAP可视化
all_latent = np.concatenate([predict_latent, real_latent], axis = 0)
cat_t = ["Real"] * real_latent.shape[0]      # 真实数据标签
cat_g = ["Predict"] * predict_latent.shape[0] # 预测数据标签
cat_rf_gt = np.append(cat_g, cat_t)

# 使用UMAP进行降维可视化
trans = umap.UMAP(random_state=42, min_dist = 0.5, n_neighbors=30).fit(all_latent)
X_embedded_pr = trans.transform(all_latent)

# 准备绘图数据
df = X_embedded_pr.copy()
df = pd.DataFrame(df)
df['x-umap'] = X_embedded_pr[:,0]
df['y-umap'] = X_embedded_pr[:,1]
df['category'] = cat_rf_gt
    
# 绘制UMAP散点图
chart_pr = ggplot(df, aes(x= 'x-umap', y= 'y-umap', colour = 'category') ) \
    + geom_point(size=0.5, alpha = 0.5) \
    + ggtitle("UMAP dimensions")
chart_pr.save("UMAP_Genetic.png")
print("UMAP_Genetic.png saved")

# 计算预测性能（R²值）
normModel = NormalizedRevisionRSquare(largeCountData = adata_test.layers["counts"].A)
r2_value, _, _ = normModel.calculate_r_square(real_data, predict_data)

# 生成背景数据用于轮廓图
background_pert = []
background_cell = []
n_cells_bk = 20  # 每个背景扰动生成20个细胞
highlights = [unseen_pert]  # 高亮显示的扰动

# 遍历所有扰动生成背景数据
for i in tqdm(range(len(adata.uns["ordered_all_trt"]))):
    pert = adata.uns["ordered_all_trt"][i]
    if pert in highlights:  # 跳过高亮扰动
        continue
    pert_embed_tmp = adata.uns["ordered_all_onehot"][i]
    Lsample_idx = np.random.choice(range(Lsample_obs.shape[0]), n_cells, replace=True)
    trt_input_fixed_bk = np.tile(pert_embed_tmp, (n_cells_bk, 1))
    _, _, _, embdata_torch_bk =  model_c.model_con(torch.tensor(trt_input_fixed_bk).float().to(device))
    pert_embed_bk = embdata_torch_bk.cpu().detach().numpy()
    library_trt_latent = Lsample_obs[Lsample_idx]
    predict_latent_bk, predict_data_bk = perturbnet_model.sample_data(pert_embed_bk, library_trt_latent)
    
    background_pert.append(pert_embed_bk )
    background_cell.append(predict_latent_bk)
    
# 合并所有背景数据
background_pert = np.concatenate(background_pert)
background_cell = np.concatenate(background_cell)

# 绘制轮廓图显示扰动空间映射
contourplot_space_mapping(predict_latent, pert_embed, background_pert, background_cell, highlight_labels = ["FOXL2/ZNF318"], colors = ["red"])

