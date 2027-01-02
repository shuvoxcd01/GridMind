import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import Env

from gridmind.policies.parameterized.base_parameterized_policy import BaseParameterizedPolicy

class PositionEncoding(nn.Module):
    def __init__(self, d_model=2, max_len=6):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        position = torch.arange(start=0, end=max_len, step=1).float().unsqueeze(1)
        embedding_index = torch.arange(start=0, end=d_model, step=2).float()

        div_term = 1 / torch.tensor(10000.0) ** (embedding_index / d_model)

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, word_embeddings):
        return word_embeddings + self.pe[: word_embeddings.size(0), :]


class Attention(nn.Module):
    def __init__(self, d_model=2):
        super().__init__()

        self.W_q = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.W_k = nn.Linear(in_features=d_model, out_features=d_model, bias=False)
        self.W_v = nn.Linear(in_features=d_model, out_features=d_model, bias=False)

        self.row_dim = 0
        self.col_dim = 1

    def forward(self, encodings_for_q, encodings_for_k, encodings_for_v, mask=None):
        q = self.W_q(encodings_for_q)
        k = self.W_k(encodings_for_k)
        v = self.W_v(encodings_for_v)

        sims = torch.matmul(q, k.transpose(dim0=self.row_dim, dim1=self.col_dim))

        scaled_sims = sims / torch.tensor(k.size(self.col_dim) ** 0.5)

        if mask is not None:
            scaled_sims = scaled_sims.masked_fill(mask=mask, value=-1e9)

        attention_percents = F.softmax(scaled_sims, dim=self.col_dim)

        attention_scores = torch.matmul(attention_percents, v)

        return attention_scores


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=2, num_heads=2):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        seq_len = x.size(0)

        # Project into Q, K, V
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)

        # Split the embedding dimensions into heads
        q = q.reshape(seq_len, self.num_heads, self.head_dim)
        k = k.reshape(seq_len, self.num_heads, self.head_dim)
        v = v.reshape(seq_len, self.num_heads, self.head_dim)

        # Put the head dimension first
        q = q.transpose(0, 1)
        k = k.transpose(0, 1)
        v = v.transpose(0, 1)

        # Each head computes its own attention matrix
        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)

        if mask is not None:
            scores = scores.masked_fill(
                mask.unsqueeze(0), float("-inf")
            )

        weights = F.softmax(scores, dim=-1)

        # Each head combines its own value vectors
        head_outputs = weights @ v

        # Concatenate all heads
        combined = head_outputs.transpose(0, 1).contiguous()
        combined = combined.reshape(seq_len, -1)

        # Final learned projection
        return self.W_o(combined)


class StateEmbedding(nn.Module):
    def __init__(self, num_features=4, d_model=16):
        super().__init__()
        self.projection = nn.Linear(1, d_model)

    def forward(self, state):
        # state: (batch_size, num_features)
        tokens = state.unsqueeze(-1)
        # (batch_size, num_features, 1)

        embeddings = self.projection(tokens)
        # (batch_size, num_features, d_model)

        return embeddings

class DiscreteActionTransformerPolicy(BaseParameterizedPolicy):
    def __init__(self, observation_shape: tuple, num_actions: int, d_model=2):
        super().__init__(observation_shape=observation_shape, num_actions=num_actions)

        num_features = observation_shape[0]

        self.state_embedding = StateEmbedding(num_features=num_features, d_model=d_model)
        self.position_encoding = PositionEncoding(d_model=d_model, max_len=num_features)
        self.self_attention = MultiHeadAttention(d_model=d_model, num_heads=2)
        self.fc_layer = nn.Linear(in_features=d_model, out_features=num_actions)

        self.loss = nn.CrossEntropyLoss()

    def forward(self, state: torch.Tensor):
        # state: (batch_size, num_features)

        state_embeddings = self.state_embedding(state)
        position_encoded = self.position_encoding(state_embeddings)

        self_attention_values = self.self_attention(
            position_encoded, mask=None
        )

        residual_connection_values = position_encoded + self_attention_values

        fc_layer_output = self.fc_layer(residual_connection_values)

        return fc_layer_output

    def get_action(self, state):
        action_probs = self.forward(state)

        action_probs = F.softmax(action_probs, dim=-1)

        action = torch.multinomial(action_probs, num_samples=1).detach().cpu().item()

        return action
    
    def get_actions(self, states):
        action_probs = self.forward(states)

        action_probs = F.softmax(action_probs, dim=-1)

        actions = torch.multinomial(action_probs, num_samples=1)

        return actions

    def get_action_prob(self, state, action):
        action_probs = self.forward(state)

        action_probs = F.softmax(action_probs, dim=-1)

        return action_probs[..., action]

    def get_log_action_prob(self, state: torch.Tensor, action: int) -> torch.Tensor:
        logits = self.forward(state)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs[..., action]

    def get_all_action_probabilities(self, states):
        action_probs = self.forward(states)

        action_probs = F.softmax(action_probs, dim=-1)

        return action_probs

    def update(self, state, action, value):
        pass



if __name__ == "__main__":
    policy = DiscreteActionTransformerPolicy(observation_shape=(4,), num_actions=2)
    dummy_state = torch.randn(1, 4)
    action = policy.get_action(dummy_state)
    print("Sampled action:", action)
    actions = policy.get_actions(dummy_state)
    print("Sampled actions:", actions)
    action_prob = policy.get_action_prob(dummy_state, action)
    print("Action probability:", action_prob)
    log_action_prob = policy.get_log_action_prob(dummy_state, action)
    print("Log action probability:", log_action_prob)
    all_action_probs = policy.get_all_action_probabilities(dummy_state)
    print("All action probabilities:", all_action_probs)
