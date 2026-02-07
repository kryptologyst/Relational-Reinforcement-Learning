"""Graph-based neural network models for Relational Reinforcement Learning."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GraphSAGE, global_mean_pool, global_max_pool
from torch_geometric.data import Data, Batch
from typing import Optional, Tuple, Dict, Any
import numpy as np


class GraphPolicyNetwork(nn.Module):
    """Graph-based policy network using Graph Convolutional Networks."""
    
    def __init__(
        self,
        node_feature_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_attention: bool = False
    ):
        super(GraphPolicyNetwork, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_attention = use_attention
        
        # Graph convolution layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        if use_attention:
            # Graph Attention Networks
            self.convs.append(GATConv(node_feature_dim, hidden_dim, heads=4, dropout=dropout))
            for _ in range(num_layers - 1):
                self.convs.append(GATConv(hidden_dim * 4, hidden_dim, heads=4, dropout=dropout))
        else:
            # Graph Convolutional Networks
            self.convs.append(GCNConv(node_feature_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        # Batch normalization
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Policy head
        if use_attention:
            policy_input_dim = hidden_dim * 4
        else:
            policy_input_dim = hidden_dim
            
        self.policy_head = nn.Sequential(
            nn.Linear(policy_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass through the graph policy network.
        
        Args:
            data: PyTorch Geometric Data object with node features and edge indices
            
        Returns:
            Action logits for each node
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch
        
        # Graph convolutions
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            if self.use_attention:
                x = conv(x, edge_index)
                x = F.elu(x)
            else:
                x = conv(x, edge_index)
                x = F.relu(x)
            
            x = bn(x)
            x = self.dropout(x)
        
        # Policy head
        action_logits = self.policy_head(x)
        
        return action_logits


class GraphQNetwork(nn.Module):
    """Graph-based Q-network for value estimation."""
    
    def __init__(
        self,
        node_feature_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
        use_attention: bool = False
    ):
        super(GraphQNetwork, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.use_attention = use_attention
        
        # Graph convolution layers
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        if use_attention:
            self.convs.append(GATConv(node_feature_dim, hidden_dim, heads=4, dropout=dropout))
            for _ in range(num_layers - 1):
                self.convs.append(GATConv(hidden_dim * 4, hidden_dim, heads=4, dropout=dropout))
        else:
            self.convs.append(GCNConv(node_feature_dim, hidden_dim))
            for _ in range(num_layers - 1):
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
        
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        # Q-value head
        if use_attention:
            q_input_dim = hidden_dim * 4
        else:
            q_input_dim = hidden_dim
            
        self.q_head = nn.Sequential(
            nn.Linear(q_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, data: Data) -> torch.Tensor:
        """Forward pass through the graph Q-network.
        
        Args:
            data: PyTorch Geometric Data object
            
        Returns:
            Q-values for each action at each node
        """
        x, edge_index = data.x, data.edge_index
        
        # Graph convolutions
        for conv, bn in zip(self.convs, self.batch_norms):
            if self.use_attention:
                x = conv(x, edge_index)
                x = F.elu(x)
            else:
                x = conv(x, edge_index)
                x = F.relu(x)
            
            x = bn(x)
            x = self.dropout(x)
        
        # Q-value head
        q_values = self.q_head(x)
        
        return q_values


class RelationalEncoder(nn.Module):
    """Relational encoder for capturing entity relationships."""
    
    def __init__(
        self,
        node_feature_dim: int,
        relation_dim: int = 32,
        hidden_dim: int = 64,
        num_relations: int = 5
    ):
        super(RelationalEncoder, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.relation_dim = relation_dim
        self.hidden_dim = hidden_dim
        self.num_relations = num_relations
        
        # Node embedding
        self.node_embedding = nn.Linear(node_feature_dim, hidden_dim)
        
        # Relation embeddings
        self.relation_embeddings = nn.Embedding(num_relations, relation_dim)
        
        # Attention mechanism for relations
        self.relation_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        
    def forward(
        self, 
        node_features: torch.Tensor, 
        relations: torch.Tensor,
        adjacency_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Encode relational information.
        
        Args:
            node_features: Node feature matrix [num_nodes, node_feature_dim]
            relations: Relation type matrix [num_nodes, num_nodes]
            adjacency_matrix: Adjacency matrix [num_nodes, num_nodes]
            
        Returns:
            Relational node embeddings [num_nodes, hidden_dim]
        """
        batch_size, num_nodes, _ = node_features.shape
        
        # Embed nodes
        node_embeds = self.node_embedding(node_features)  # [batch, num_nodes, hidden_dim]
        
        # Get relation embeddings
        relation_embeds = self.relation_embeddings(relations.long())  # [batch, num_nodes, num_nodes, relation_dim]
        
        # Compute relational context
        # For each node, aggregate information from its neighbors based on relations
        relational_contexts = []
        
        for i in range(num_nodes):
            # Get neighbors of node i
            neighbors = adjacency_matrix[:, i].unsqueeze(-1)  # [batch, num_nodes, 1]
            
            # Weight neighbor features by relation types
            neighbor_features = node_embeds * neighbors  # [batch, num_nodes, hidden_dim]
            relation_weights = relation_embeds[:, i, :, :]  # [batch, num_nodes, relation_dim]
            
            # Compute attention over neighbors
            attended_features, _ = self.relation_attention(
                node_embeds[:, i:i+1, :],  # Query: current node
                neighbor_features,  # Key: neighbor features
                neighbor_features,  # Value: neighbor features
                key_padding_mask=(1 - neighbors.squeeze(-1)).bool()  # Mask non-neighbors
            )
            
            relational_contexts.append(attended_features)
        
        # Concatenate relational contexts
        relational_context = torch.cat(relational_contexts, dim=1)  # [batch, num_nodes, hidden_dim]
        
        # Project to output
        output = self.output_projection(relational_context)
        
        return output


class GraphAttentionPolicy(nn.Module):
    """Policy network using graph attention mechanisms."""
    
    def __init__(
        self,
        node_feature_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        num_attention_heads: int = 4,
        dropout: float = 0.1
    ):
        super(GraphAttentionPolicy, self).__init__()
        
        self.node_feature_dim = node_feature_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.num_attention_heads = num_attention_heads
        
        # Graph attention layers
        self.gat_layers = nn.ModuleList([
            GATConv(node_feature_dim, hidden_dim, heads=num_attention_heads, dropout=dropout),
            GATConv(hidden_dim * num_attention_heads, hidden_dim, heads=1, dropout=dropout)
        ])
        
        # Policy head
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, data: Data) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with attention weights.
        
        Args:
            data: PyTorch Geometric Data object
            
        Returns:
            Tuple of (action_logits, attention_weights)
        """
        x, edge_index = data.x, data.edge_index
        
        # First GAT layer
        x, att1 = self.gat_layers[0](x, edge_index, return_attention_weights=True)
        x = F.elu(x)
        
        # Second GAT layer
        x, att2 = self.gat_layers[1](x, edge_index, return_attention_weights=True)
        
        # Policy head
        action_logits = self.policy_head(x)
        
        return action_logits, (att1, att2)


def create_graph_data(
    node_features: np.ndarray,
    adjacency_matrix: np.ndarray,
    device: torch.device
) -> Data:
    """Create PyTorch Geometric Data object from numpy arrays.
    
    Args:
        node_features: Node feature matrix [num_nodes, feature_dim]
        adjacency_matrix: Adjacency matrix [num_nodes, num_nodes]
        device: Target device
        
    Returns:
        PyTorch Geometric Data object
    """
    # Convert to tensors
    x = torch.tensor(node_features, dtype=torch.float32, device=device)
    
    # Convert adjacency matrix to edge indices
    edge_indices = torch.nonzero(adjacency_matrix, as_tuple=False).t().contiguous()
    edge_indices = edge_indices.to(device)
    
    return Data(x=x, edge_index=edge_indices)
