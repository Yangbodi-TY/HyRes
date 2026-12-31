from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


@dataclass
class HypergraphData:
    H: torch.Tensor


class HypergraphAttentionLayer(nn.Module):

    def __init__(self, out_dim: int, dropout: float = 0.1):
        super().__init__()
        self.a_node_edge = nn.Linear(2 * out_dim, 1, bias=False)
        self.a_edge_node = nn.Linear(2 * out_dim, 1, bias=False)
        self.leakyrelu = nn.LeakyReLU(0.2)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_emb: torch.Tensor, H: torch.Tensor):

        H = H.coalesce()
        indices = H.indices()   #indices 是稀疏 COO 格式的索引
        node_ids, edge_ids = indices[0], indices[1]
        connected_nodes = x[node_ids]   #取出每个“节点-超边”关联对应的节点特征

        # Node -> Edge
        node_to_edge_score = self.leakyrelu(self.a_node_edge(torch.cat([connected_nodes, edge_emb[edge_ids]], dim=-1))).squeeze(-1)
        node_to_edge_logits = torch.sparse_coo_tensor(indices, node_to_edge_score, H.size(), device=H.device).coalesce()   #用原来的稀疏坐标 indices（即 H 非零的位置），但把值换成 node_to_edge_score node_to_edge_logits[n, e] 就是节点 n 对超边 e 的原始注意力分数。如果节点 n 不属于超边 e，那么 node_to_edge_logits[n, e] = 0
        node_to_edge_attn = torch.sparse.softmax(node_to_edge_logits, dim=0)   #按列做 softmax
        updated_edge_emb = node_to_edge_attn.transpose(0, 1).to_dense() @ x

        # Edge -> Node
        edge_to_node_score = self.leakyrelu(self.a_edge_node(torch.cat([connected_nodes, updated_edge_emb[edge_ids]], dim=-1))).squeeze(-1)
        edge_to_node_logits = torch.sparse_coo_tensor(indices, edge_to_node_score, H.size(), device=H.device).coalesce()
        edge_to_node_attn = torch.sparse.softmax(edge_to_node_logits, dim=1)

        message = edge_to_node_attn.to_dense() @ updated_edge_emb
        return self.norm(x + self.dropout(message)), updated_edge_emb

    

class HypergraphEncoder(nn.Module):

    def __init__(self, hidden_dim: int, num_layers: int = 2, dropout: float = 0.1):

        super().__init__()
        self.layers = nn.ModuleList(
            [HypergraphAttentionLayer(hidden_dim, dropout) for _ in range(num_layers)]
        )

    def forward(self, drug_emb: torch.Tensor, cell_emb: torch.Tensor, hypergraph: HypergraphData):

        x = torch.cat([drug_emb, cell_emb], dim=0)
        H = hypergraph.H.coalesce()
        degree = torch.sparse.sum(H, dim=0).to_dense()
        edge_emb = (H.transpose(0, 1).to_dense() @ x) / degree.clamp_min(1).unsqueeze(-1)
        for layer in self.layers:
            x, edge_emb = layer(x, edge_emb, H)
        return x

class RetrievalEncoder(nn.Module):

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.feature_encoder = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.score_encoder = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )


    def _encode_triplet(self, a, b, c):

        features = torch.cat([a + b, torch.abs(a - b), c], dim=-1)
        return self.feature_encoder(features)

    def encode_query(self, node_emb, query_edges):
        # query_edges: [B, 3] = (drug_a, drug_b, cell)
        a_id, b_id, c_id = query_edges.unbind(dim=1)
        return self._encode_triplet(
            node_emb[a_id], node_emb[b_id], node_emb[c_id]
        )

    def forward(self, node_emb, retrieval_data):
        relation_type = retrieval_data["relation_type"]
        x = retrieval_data["record_x"]
        y = retrieval_data["record_y"]
        context = retrieval_data["record_context"]

        is_dd = relation_type == 0
        second_drug_id = torch.where(is_dd, y, context)
        cell_id = torch.where(is_dd, context, y)

        record_features = self._encode_triplet(
            node_emb[x], node_emb[second_drug_id], node_emb[cell_id]
        )
        score = retrieval_data["record_score"].reshape(-1, 1)
        score = (score - retrieval_data["score_mean"]) / retrieval_data["score_std"]

        if self.ablation == "no_score":
            return record_features
        return record_features + self.score_encoder(score)
        


class RetrievalAggregator(nn.Module):

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.out_norm = nn.LayerNorm(hidden_dim, elementwise_affine=False)

    def forward(self, query_emb, group_ids, retrieval_data, record_emb, query_train_ids=None):


        # [B, 3, K]，三个关系组分别为 DD(A,B)、DC(A,C)、DC(B,C)
        retrieved_record_ids = retrieval_data["group_record_ids"][group_ids]

        valid_mask = retrieved_record_ids >= 0
        safe_record_ids = retrieved_record_ids.clamp_min(0)
        if query_train_ids is not None:
            source_edge_ids = retrieval_data["source_edge_ids"][safe_record_ids]
            valid_mask = valid_mask & (source_edge_ids != query_train_ids.reshape(-1, 1, 1))

        retrieved_emb = record_emb[safe_record_ids]  # [B, 3, K, H]

        # DD：独立平均聚合
        dd_valid = valid_mask[:, 0, :]
        dd_values = retrieved_emb[:, 0, :, :]
        dd_mask = dd_valid.unsqueeze(-1).to(dd_values.dtype)
        dd_emb = ((dd_values * dd_mask).sum(dim=1)/ dd_mask.sum(dim=1).clamp_min(1.0))

        # DC：AC、BC 合并后统一平均聚合
        B, K, H_dim = retrieved_emb.shape[0], retrieved_emb.shape[2], retrieved_emb.shape[3]
        dc_valid = valid_mask[:, 1:, :].reshape(B, 2 * K)
        dc_values = retrieved_emb[:, 1:, :, :].reshape(B, 2 * K, H_dim)
        dc_mask = dc_valid.unsqueeze(-1).to(dc_values.dtype)
        dc_emb = ((dc_values * dc_mask).sum(dim=1)/ dc_mask.sum(dim=1).clamp_min(1.0))

        # 输出归一化
        relation_emb= self.out_norm(torch.stack([dd_emb, dc_emb], dim=1))
        dd_emb, dc_emb = relation_emb.unbind(dim=1)

        #仅训练时生效
        if self.training:
            dd_drop_rate = 0.20   # 定死了 0.2 0.25
            dc_drop_rate = 0.25   

            # 每个样本独立决定是否隐藏 DD
            dd_keep_mask = (
                torch.rand(dd_emb.size(0), 1, device=dd_emb.device)
                >= dd_drop_rate
            ).to(dd_emb.dtype)

            # 每个样本独立决定是否隐藏 DC
            dc_keep_mask = (
                torch.rand(dc_emb.size(0), 1, device=dc_emb.device)
                >= dc_drop_rate
            ).to(dc_emb.dtype)

            dd_emb = dd_emb * dd_keep_mask
            dc_emb = dc_emb * dc_keep_mask
            
        if self.ablation in ("no_dd", "no_dd_dc"):
            dd_emb = torch.zeros_like(dd_emb)
        if self.ablation in ("no_dc", "no_dd_dc"):
            dc_emb = torch.zeros_like(dc_emb)
        return torch.cat([query_emb, dd_emb, dc_emb], dim=-1)



class PredictionHead(nn.Module):

    def __init__(self, input_dim, hidden_dim):

        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x):
        return self.mlp(x).squeeze(-1)



class DrugSynergyModel(nn.Module):

    def __init__(self, smiles_in_dim: int, cell_in_dim: int, hidden_dim: int = 128, num_layers: int = 2, dropout: float = 0.1, mode="hypergraph_only",ablation="full"):

        super().__init__()

        self.mode = mode
        self.use_hypergraph = mode == "hypergraph_only"
        self.use_retrieval = mode == "retrieval_only"

        if self.use_hypergraph:

            self.hypergraph_smiles_proj = nn.Sequential(nn.Linear(smiles_in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.2))
            self.hypergraph_cell_proj = nn.Sequential(nn.Linear(cell_in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.2))
            self.hypergraph_encoder = HypergraphEncoder(hidden_dim, num_layers, dropout)
            self.hypergraph_head = PredictionHead(3 * hidden_dim, hidden_dim)

        if self.use_retrieval:

            self.retrieval_smiles_proj = nn.Sequential(nn.Linear(smiles_in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.2))
            self.retrieval_cell_proj = nn.Sequential(nn.Linear(cell_in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.LeakyReLU(0.2))
            self.retrieval_encoder = RetrievalEncoder(hidden_dim, dropout)
            self.retrieval_aggregator = RetrievalAggregator(hidden_dim)
            self.retrieval_encoder.ablation = ablation
            self.retrieval_aggregator.ablation = ablation
            self.retrieval_head = PredictionHead(3 * hidden_dim, hidden_dim)

    def encode(self, smiles_feat, cell_feat, hypergraph=None, retrieval_data=None):

        enc = {}

        if self.use_hypergraph:
            drug, cell = self.hypergraph_smiles_proj(smiles_feat), self.hypergraph_cell_proj(cell_feat)
            enc["hypergraph_node_emb"] = self.hypergraph_encoder(drug, cell, hypergraph)

        if self.use_retrieval:
            drug, cell = self.retrieval_smiles_proj(smiles_feat), self.retrieval_cell_proj(cell_feat)

            node_emb = torch.cat([drug, cell], dim=0)
            record_emb = self.retrieval_encoder(node_emb, retrieval_data)

            enc.update({
                "retrieval_node_emb": node_emb,
                "record_emb": record_emb,
            })

        return enc

    def predict_logits(self, enc, query_edges, retrieval_data=None, group_ids=None, query_train_ids=None):

        # 超图模块
        if self.use_hypergraph:
            node_emb = enc["hypergraph_node_emb"]
            a_id, b_id, c_id = query_edges.unbind(dim=1)

            features=torch.cat([node_emb[a_id], node_emb[b_id], node_emb[c_id]], dim=-1)
            return self.hypergraph_head(features)

        # 检索模块
        query_emb = self.retrieval_encoder.encode_query(enc["retrieval_node_emb"], query_edges)
        representation = self.retrieval_aggregator(
            query_emb=query_emb,
            group_ids=group_ids,
            retrieval_data=retrieval_data,
            record_emb=enc["record_emb"],
            query_train_ids=query_train_ids,
        )

        return self.retrieval_head(representation)
