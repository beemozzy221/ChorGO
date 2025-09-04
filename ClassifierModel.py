import torch
import torch.nn as nn
import torch.nn.functional as F
from GOClassifier import HierarchicalGOModel
from torch_geometric.nn import GCNConv, global_mean_pool


class ProteinModel(nn.Module):
    def __init__(self, go_connector_dims, classifier:HierarchicalGOModel, seq_dim=1024, net_dim=128, hidden_dim=128, graph_hidden=64):
        """
        Args:
            seq_dim (int): Dimension of seq_embeds (input default 1024)
            net_dim (int): Dimension of net_embeds (input default 512)
            go_connector dims(int): Must match input dimensions for the GOClassifier layers
        """
        super().__init__()

        self.classifier = classifier
        self.seq_dim = seq_dim
        self.net_dim = net_dim

        # Graph encoder (2-layer GCN)
        self.conv1 = GCNConv(in_channels=26, out_channels=graph_hidden)
        self.conv2 = GCNConv(in_channels=graph_hidden, out_channels=graph_hidden)

        # Sequence + network embedding projections
        self.seq_proj = nn.Linear(seq_dim, hidden_dim)
        self.net_proj = nn.Linear(net_dim, hidden_dim)

        # Fusion
        self.fc1 = nn.Linear(graph_hidden + hidden_dim*2, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, go_connector_dims)

    def forward(self, data):
        # Graph part
        x, edge_index, batch = data.x, data.edge_index, data.batch
        batch_size = data.batch.max().item() + 1

        seq_embeds = data.seq_embeds.view(batch_size, self.seq_dim)
        net_embeds = data.net_embeds.view(batch_size, self.net_dim)

        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        graph_embed = global_mean_pool(x, batch)  # [batch_size, graph_hidden]

        # Sequence + network part
        seq_embed = F.relu(self.seq_proj(seq_embeds))  # [batch_size, hidden_dim]
        net_embed = F.relu(self.net_proj(net_embeds))  # [batch_size, hidden_dim]

        # Fusion
        combined = torch.cat([graph_embed, seq_embed, net_embed], dim=-1)
        out = F.relu(self.fc1(combined))
        out = self.fc2(out)

        # Final classification
        logits = self.classifier(out)

        return logits
