import numpy as np
from torch.distributions import Categorical
import torch
import torch.nn as nn
import torch.nn.functional as F
import setting


    
class DuelingNet(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, num_layers):
        super(DuelingNet, self).__init__()
        
        # Initialize the feature layers
        self.feature_layers = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                # First layer from input dimension to hidden dimension
                layer = nn.Linear(in_dim, hidden_dim)
            else:
                # Subsequent hidden layers
                layer = nn.Linear(hidden_dim, hidden_dim)
            self.feature_layers.append(layer)
        
        # Set value layer
        self.value_layer = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.value_layer.weight, mean=0., std=0.3)
        nn.init.constant_(self.value_layer.bias, 0.1)
        
        # Set advantage layer
        self.advantage_layer = nn.Linear(hidden_dim, out_dim)
        nn.init.normal_(self.advantage_layer.weight, mean=0., std=0.3)
        nn.init.constant_(self.advantage_layer.bias, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pass input through feature layers
        for layer in self.feature_layers:
            x = torch.relu(layer(x))
        
        # Calculate value and advantage
        value = self.value_layer(x)
        advantage = self.advantage_layer(x)
        
        # Combine them into the final Q-values
        q = value + advantage - advantage.mean(dim=-1, keepdim=True)
        
        return q


    






class DuelingNet(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        embedding_dim: int | None = None,
        return_embedding_by_default: bool = False,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.return_embedding_by_default = return_embedding_by_default

        self.feature_layers = nn.ModuleList()

        for i in range(num_layers):
            layer_in = in_dim if i == 0 else hidden_dim
            self.feature_layers.append(nn.Linear(layer_in, hidden_dim))

        # Optional embedding projection
        if embedding_dim is not None:
            self.embedding_layer = nn.Linear(hidden_dim, embedding_dim)
            q_input_dim = embedding_dim
        else:
            self.embedding_layer = None
            q_input_dim = hidden_dim

        self.value_layer = nn.Linear(q_input_dim, 1)
        self.advantage_layer = nn.Linear(q_input_dim, out_dim)

        self._init_weights()

    def _init_weights(self):
        for layer in self.feature_layers:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.constant_(layer.bias, 0.0)

        if self.embedding_layer is not None:
            nn.init.kaiming_normal_(self.embedding_layer.weight, nonlinearity="relu")
            nn.init.constant_(self.embedding_layer.bias, 0.0)

        nn.init.normal_(self.value_layer.weight, mean=0.0, std=0.3)
        nn.init.constant_(self.value_layer.bias, 0.1)

        nn.init.normal_(self.advantage_layer.weight, mean=0.0, std=0.3)
        nn.init.constant_(self.advantage_layer.bias, 0.1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Shared hidden representation before optional embedding projection."""
        for layer in self.feature_layers:
            x = F.relu(layer(x))
        return x

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the downstream embedding.

        If embedding_dim is provided, returns k-dimensional embedding.
        If not, returns the final hidden representation.
        """
        h = self.encode(x)

        if self.embedding_layer is not None:
            h = self.embedding_layer(h)

        return h

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool | None = None,
    ):
        if return_embedding is None:
            return_embedding = self.return_embedding_by_default

        h = self.get_embedding(x)

        value = self.value_layer(h)
        advantage = self.advantage_layer(h)

        q = value + advantage - advantage.mean(dim=-1, keepdim=True)

        if return_embedding:
            return q, h

        return q