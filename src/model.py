
import math
import torch
import torch.nn as nn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=128, n_heads=4):
        super().__init__()

        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.W_Q = nn.Linear(d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.W_O = nn.Linear(d_model, d_model, bias=False)

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch_size, seq_len, d_model = x.shape

        # Query, key and value projections
        Q = self.W_Q(x)
        K = self.W_K(x)
        V = self.W_V(x)

        # Separate the attention heads
        Q = Q.reshape(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        K = K.reshape(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        V = V.reshape(batch_size, seq_len, self.n_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product attention
        scores = Q @ K.transpose(-2, -1)
        scores = scores / math.sqrt(self.d_head)

        # Causal attention mask
        mask = torch.tril(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool)
        )

        scores = scores.masked_fill(~mask, float("-inf"))

        attention = self.softmax(scores)

        # Weighted combination of values
        z = attention @ V

        # Combine attention heads
        z = z.transpose(1, 2).reshape(batch_size, seq_len, d_model)

        return self.W_O(z)


class MLP(nn.Module):
    def __init__(self, d_model=128, d_mlp=512):
        super().__init__()

        self.W_in = nn.Linear(d_model, d_mlp)
        self.relu = nn.ReLU()
        self.W_out = nn.Linear(d_mlp, d_model)

    def forward(self, x):
        x = self.W_in(x)
        x = self.relu(x)
        x = self.W_out(x)

        return x


class GrokkingTransformer(nn.Module):
    def __init__(self, p=113, d_model=128, n_heads=4, d_mlp=512):
        super().__init__()

        self.p = p
        self.d_model = d_model
        self.vocab_size = p + 1
        self.seq_len = 3

        # Embedding layers
        self.embedding = nn.Embedding(self.vocab_size, d_model)
        self.pos_embedding = nn.Embedding(self.seq_len, d_model)

        # Transformer components
        self.attention = MultiHeadAttention(d_model, n_heads)
        self.mlp = MLP(d_model, d_mlp)

        # Output projection
        self.unembedding = nn.Linear(
            d_model, self.vocab_size, bias=False
        )

        self.initialize_weights()

    def initialize_weights(self):
        std = 1 / math.sqrt(self.d_model)

        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0, std=std)

                if isinstance(module, nn.Linear):
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

        nn.init.normal_(
            self.unembedding.weight,
            mean=0,
            std=1 / math.sqrt(self.vocab_size)
        )

    def forward(self, tokens):
        # Append the equals-sign token
        equals = torch.full(
            (tokens.shape[0], 1),
            self.p,
            dtype=torch.long,
            device=tokens.device
        )

        tokens = torch.cat((tokens, equals), dim=1)

        # Token and positional embeddings
        positions = torch.arange(self.seq_len, device=tokens.device)

        x = self.embedding(tokens) + self.pos_embedding(positions)

        # Attention with residual connection
        x = x + self.attention(x)

        # MLP with residual connection
        x = x + self.mlp(x)

        # Predict the answer from the final position
        logits = self.unembedding(x[:, -1, :])

        return logits
