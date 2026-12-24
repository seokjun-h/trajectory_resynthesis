import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporallyBatchedAdditiveAttention(nn.Module):
    def __init__(self, encoder_hidden_state_dim, decoder_hidden_state_dim, internal_dim=None):
        super().__init__()

        if internal_dim is None:
            internal_dim = int((encoder_hidden_state_dim + decoder_hidden_state_dim) / 2)

        self.w1 = nn.Linear(encoder_hidden_state_dim, internal_dim, bias=False)
        self.w2 = nn.Linear(decoder_hidden_state_dim, internal_dim, bias=False)
        self.v = nn.Linear(internal_dim, 1, bias=False)

    def score(self, encoder_state, decoder_state):
        return self.v(
            torch.tanh(self.w1(encoder_state) + torch.unsqueeze(self.w2(decoder_state), dim=1))
        )

    def forward(self, encoder_states, decoder_state):
        score_vec = self.score(encoder_states, decoder_state)

        attention_probs = F.softmax(score_vec, dim=1)

        final_context_vec = torch.sum(attention_probs * encoder_states, dim=1)

        return final_context_vec, torch.squeeze(torch.transpose(attention_probs, 1, 2), dim=3)
