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

from perturbnet.util import * 
from perturbnet.cinn.flow import * 
from perturbnet.genotypevae.genotypeVAE import *
from perturbnet.data_vae.vae import *
from perturbnet.cinn.flow_generate import SCVIZ_CheckNet2Net

adata = ad.read_h5ad("/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/example_data/Norman_example.h5ad")

path_data = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/sparse_gene_anno_matrix.npz"
data_npz = sparse.load_npz(path_data).toarray()
path_geneanno = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/"
gene_data = np.load(os.path.join(path_geneanno, 'gene.npy'))
indices_with_anno = []
indices_lib = []
perturb_uni = np.array(["AHR", "ARID1A"])
for i in range(perturb_uni.shape[0]):
    gene = perturb_uni[i]
    indice = np.where(gene_data == gene)[0]
    
    if len(indice) != 0:
        indices_with_anno.append(i)
        indices_lib.append(indice[0])
onehot_data = data_npz[indices_lib]
print(onehot_data.shape)

create_train_test_splits_by_key(adata,train_ratio = 0.8, add_key = "split_example", split_key = "perturb_string", 
                                control = ["ctrl"]
                                , random_seed=42)

adata.write_h5ad("/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/example_data/Norman_example.h5ad")

adata_train = adata[adata.obs.split_example == "train",:].copy()
adata_test = adata[adata.obs.split_example == "test",:].copy()

scvi_model_save_path = "./Norman_example/cellvae/"
scvi.data.setup_anndata(adata_train , layer = "counts")
scvi_model = scvi.model.SCVI(adata_train, n_latent = 10) 
scvi_model.train(n_epochs = 500,frequency = 20)
scvi_model.save(scvi_model_save_path )

train_loss = np.array(scvi_model.history["elbo_train_set"])
valid_loss = np.array(scvi_model.history["elbo_test_set"])
trainvalid_loss = np.concatenate([train_loss.reshape([train_loss.shape[0], 1]), 
									  valid_loss.reshape([valid_loss.shape[0], 1])], axis = 1)
trainvalid_loss_pd = pd.DataFrame(trainvalid_loss)
trainvalid_loss_pd.columns = ['train_loss', 'valid_loss']
trainvalid_loss_pd['Epoch'] = np.arange(train_loss.shape[0]) * 20
newfig = trainvalid_loss_pd.iloc[1:,].set_index('Epoch').plot(figsize = [8,6 ], fontsize = 20).get_figure()
plt.title("Loss SCVI")
plt.savefig("Loss_SCVI.png")
print("Loss_SCVI.png saved")