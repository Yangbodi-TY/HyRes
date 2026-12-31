import numpy as np
import torch
from model import  HypergraphData
import random

#随机种子
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

#构建稀疏矩阵
def _make_incidence_matrix(edges: np.ndarray, num_nodes: int,device: str) -> torch.Tensor:
    num_edges = int(len(edges))
    node_ids = edges.reshape(-1)
    edge_ids = np.repeat(np.arange(num_edges, dtype=np.int64), edges.shape[1])
    indices = torch.as_tensor(
        np.vstack([node_ids, edge_ids]), dtype=torch.long, device=device
    )
    values = torch.ones(len(node_ids), dtype=torch.float32, device=device)
    return torch.sparse_coo_tensor(
        indices, values, size=(num_nodes, num_edges), device=device
    ).coalesce()

#构建超图
def build_fold_hypergraph(fold_data, num_nodes: int, device: str):
    
    synergy_mask = fold_data.train_labels == 1
    synergy_edges = fold_data.train_edges[synergy_mask]

    hypergraph = HypergraphData(H=_make_incidence_matrix(synergy_edges, num_nodes=num_nodes, device=device))
    return hypergraph


#构建检索记录
def prepare_retrieval_data(fold,novel_edges=None):

    train_edges = fold.train_edges
    train_scores = fold.train_scores

    score_mean = float(train_scores.mean())
    score_std = float(train_scores.std() + 1e-6)

    # relation group
    # group_id = 0 表示没有匹配的检索记录
    relation_to_group_id = {}   #关系编号字典
    group_members = [[]]       # 每个关系组包含的检索记录编号列表

    def get_group_id(key):
        if key not in relation_to_group_id:
            relation_to_group_id[key] = len(group_members)
            group_members.append([])  #添加一个空列表
        return relation_to_group_id[key]


    # 构建检索记录
    relation_type = []        	# 关系类型，0 表示 DD，1 表示 DC
    record_x = []           #固定关系的第一个实体ID
    record_y = []           #固定关系的第二个实体ID
    record_context = []      #该实验中剩余的实体ID
    record_score = []           #原始训练实验的协同分数
    source_edge_ids = []              	# 每条检索记录对应的原始训练样本编号

    def add_record(kind, x, y, context, score, source_edge_id, relation_key):
        record_id = len(relation_type)   	# 当前检索记录编号

        relation_type.append(kind)
        record_x.append(x)
        record_y.append(y)
        record_context.append(context)
        record_score.append(score)
        source_edge_ids.append(source_edge_id)

        group_id = get_group_id(relation_key)     	# 获取当前关系对应的组编号
        group_members[group_id].append(record_id)

    for edge_id, (a, b, c) in enumerate(train_edges):

        score = float(train_scores[edge_id])

        add_record(kind=0, x=a, y=b, context=c, score=score, source_edge_id=edge_id, relation_key=("DD", a, b))

        add_record(kind=1, x=a, y=c, context=b, score=score, source_edge_id=edge_id, relation_key=("DC", a, c))

        add_record(kind=1, x=b, y=c, context=a, score=score, source_edge_id=edge_id, relation_key=("DC", b, c))


    # group -> record ids
    max_group_size = max(len(x) for x in group_members)   #由于要对齐 找出group_members的最长组
    group_record_ids = np.full((len(group_members), max_group_size), -1, dtype=np.int64)   	# 使用 -1 填充不同长度的关系组
    for group_id, members in enumerate(group_members):   #把每个组的记录填进去
        if len(members) > 0:
            group_record_ids[group_id, :len(members)] = members

    def match_relation_groups(edges):   	# 为每个查询样本匹配一个 DD 关系组和两个 DC 关系组

        group_ids = np.zeros((len(edges), 3),dtype=np.int64)

        for i, (a, b, c) in enumerate(edges):

            group_ids[i, 0] = relation_to_group_id.get(("DD", a, b), 0)

            group_ids[i, 1] = relation_to_group_id.get(("DC", a, c), 0)

            group_ids[i, 2] = relation_to_group_id.get(("DC", b, c), 0)

        return group_ids

    return {
        "relation_type": np.asarray(relation_type, dtype=np.int64),
        "record_x": np.asarray(record_x, dtype=np.int64),
        "record_y": np.asarray(record_y, dtype=np.int64),
        "record_context": np.asarray(record_context, dtype=np.int64),
        "record_score": np.asarray(record_score, dtype=np.float32),
        "source_edge_ids": np.asarray(source_edge_ids, dtype=np.int64),

        "group_record_ids": group_record_ids,

        "score_mean": np.asarray(score_mean, dtype=np.float32),
        "score_std": np.asarray(score_std, dtype=np.float32),

        "train": match_relation_groups(fold.train_edges),
        "valid": match_relation_groups(fold.valid_edges),
        "test": match_relation_groups(fold.test_edges),
        **({"novel": match_relation_groups(novel_edges)} if novel_edges is not None else {}),
    }