import sys
import os
import numpy as np
from scipy import sparse

def load_go_annotation_data(path_data, path_geneanno):
    """
    加载基因本体(GO)注释数据
    
    参数:
    path_data: GO注释矩阵文件路径 (.npz格式)
    path_geneanno: 基因注释目录路径
    
    返回:
    data_npz: GO注释矩阵 (密集矩阵格式)
    gene_data: 基因名称列表
    """
    # 加载稀疏GO注释矩阵并转换为密集矩阵
    data_npz = sparse.load_npz(path_data).toarray()
    print(f"GO注释矩阵形状: {data_npz.shape}")
    
    # 加载基因名称列表
    gene_data = np.load(os.path.join(path_geneanno, 'gene.npy'))
    print(f"基因库中总基因数量: {len(gene_data)}")
    
    return data_npz, gene_data

def extract_gene_go_embeddings(target_genes, data_npz, gene_data):
    """
    提取特定基因的GO注释嵌入向量
    
    参数:
    target_genes: 目标基因列表 (numpy array或list)
    data_npz: GO注释矩阵
    gene_data: 基因名称列表
    
    返回:
    onehot_data: 目标基因的one-hot编码GO注释向量
    indices_with_anno: 有注释的基因在目标列表中的索引
    indices_lib: 基因在库中的索引
    """
    indices_with_anno = []  # 存储有注释的基因索引
    indices_lib = []        # 存储在库中找到的基因索引
    
    print(f"开始处理 {len(target_genes)} 个目标基因...")
    
    # 遍历目标基因，找到它们在基因库中的位置
    for i, gene in enumerate(target_genes):
        # 查找基因在库中的索引
        indice = np.where(gene_data == gene)[0]
        
        if len(indice) != 0:  # 如果找到该基因
            indices_with_anno.append(i)
            indices_lib.append(indice[0])
            print(f"找到基因 {gene}: 在目标列表第{i}位，在基因库第{indice[0]}位")
        else:
            print(f"警告: 基因 {gene} 在基因库中未找到")
    
    # 提取目标基因的one-hot编码GO注释向量
    if indices_lib:
        onehot_data = data_npz[indices_lib]
        print(f"成功提取 {len(indices_lib)} 个基因的GO注释向量")
        print(f"GO注释向量形状: {onehot_data.shape}")
        
        # 显示每个基因的GO注释统计信息
        for i, gene_idx in enumerate(indices_lib):
            gene_name = target_genes[indices_with_anno[i]]
            go_count = np.sum(onehot_data[i])
            print(f"基因 {gene_name}: {int(go_count)} 个GO注释")
    else:
        onehot_data = np.array([])
        print("警告: 没有找到任何目标基因的GO注释")
    
    return onehot_data, indices_with_anno, indices_lib

def analyze_go_annotations(onehot_data, target_genes, indices_with_anno):
    """
    分析GO注释的统计信息
    
    参数:
    onehot_data: GO注释向量矩阵
    target_genes: 目标基因列表
    indices_with_anno: 有注释的基因索引
    """
    if len(onehot_data) == 0:
        print("没有GO注释数据可分析")
        return
    
    print("\n=== GO注释统计分析 ===")
    
    # 计算每个基因的GO注释数量
    go_counts_per_gene = np.sum(onehot_data, axis=1)
    print(f"每个基因的GO注释数量:")
    for i, count in enumerate(go_counts_per_gene):
        gene_name = target_genes[indices_with_anno[i]]
        print(f"  {gene_name}: {int(count)} 个注释")
    
    # 计算每个GO项的基因覆盖数量
    go_coverage = np.sum(onehot_data, axis=0)
    active_go_terms = np.sum(go_coverage > 0)
    print(f"\n活跃GO项统计:")
    print(f"  总GO项数量: {len(go_coverage)}")
    print(f"  活跃GO项数量: {active_go_terms}")
    print(f"  平均每个GO项覆盖基因数: {np.mean(go_coverage[go_coverage > 0]):.2f}")
    
    # 分析基因间的GO注释重叠
    if len(onehot_data) > 1:
        print(f"\n基因间GO注释重叠分析:")
        for i in range(len(onehot_data)):
            for j in range(i+1, len(onehot_data)):
                gene1 = target_genes[indices_with_anno[i]]
                gene2 = target_genes[indices_with_anno[j]]
                overlap = np.sum(onehot_data[i] * onehot_data[j])
                union = np.sum((onehot_data[i] + onehot_data[j]) > 0)
                jaccard = overlap / union if union > 0 else 0
                print(f"  {gene1} vs {gene2}: 重叠{int(overlap)}个, Jaccard相似度={jaccard:.3f}")

def save_go_embeddings(onehot_data, target_genes, indices_with_anno, output_path):
    """
    保存GO嵌入结果
    
    参数:
    onehot_data: GO注释向量矩阵
    target_genes: 目标基因列表
    indices_with_anno: 有注释的基因索引
    output_path: 输出文件路径
    """
    if len(onehot_data) == 0:
        print("没有GO注释数据可保存")
        return
    
    # 创建保存目录
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 保存GO嵌入矩阵
    np.save(output_path, onehot_data)
    print(f"GO嵌入矩阵已保存到: {output_path}")
    
    # 保存基因名称映射
    gene_names = [target_genes[i] for i in indices_with_anno]
    gene_mapping_path = output_path.replace('.npy', '_gene_mapping.npy')
    np.save(gene_mapping_path, gene_names)
    print(f"基因名称映射已保存到: {gene_mapping_path}")

def main():
    """
    主函数：演示GO嵌入提取的完整流程
    """
    print("=== GO注释嵌入提取脚本 ===\n")
    
    # 设置文件路径
    path_data = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/sparse_gene_anno_matrix.npz"
    path_geneanno = "/ssdwork/zangzelin/lck/zq/PerturbNet/PerturbNet_reproduce/pretrained_model/genotypeVAE/"
    
    # 定义目标扰动基因
    target_genes = np.array(["AHR", "ARID1A"])
    print(f"目标基因: {list(target_genes)}\n")
    
    # 1. 加载GO注释数据
    print("步骤1: 加载GO注释数据")
    data_npz, gene_data = load_go_annotation_data(path_data, path_geneanno)
    print()
    
    # 2. 提取基因GO嵌入
    print("步骤2: 提取基因GO嵌入")
    onehot_data, indices_with_anno, indices_lib = extract_gene_go_embeddings(
        target_genes, data_npz, gene_data
    )
    print()
    
    # 3. 分析GO注释
    print("步骤3: 分析GO注释")
    analyze_go_annotations(onehot_data, target_genes, indices_with_anno)
    print()
    
    # 4. 保存结果
    print("步骤4: 保存GO嵌入结果")
    output_path = "./GO_embeddings/target_genes_go_embeddings.npy"
    save_go_embeddings(onehot_data, target_genes, indices_with_anno, output_path)
    print()
    
    print("=== GO注释嵌入提取完成 ===")
    
    return onehot_data, indices_with_anno, indices_lib

if __name__ == "__main__":
    # 运行主函数
    onehot_data, indices_with_anno, indices_lib = main()
