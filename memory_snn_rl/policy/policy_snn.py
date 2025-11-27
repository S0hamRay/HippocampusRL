# policy_snn.py
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

class PolicySNN(nn.Module):
    """
    Policy SNN that consumes a sequence of observations across time.
    - Expects `seq` of shape [T, batch, obs_dim]
    - Integrates spikes across timesteps and returns action probabilities.
    - Returns (action_probs, spike_record) where spike_record is list of spikes per timestep.
    """
    def __init__(
        self,
        obs_dim,
        hidden_dim,
        action_dim,
        beta=0.9,
        spike_grad=surrogate.fast_sigmoid(),
    ):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, seq):
        """
        seq: [T, batch, obs_dim]
        returns: action_probs [batch, action_dim], spike_rec (list of [batch, hidden_dim] tensors)
        """
        T, batch, _ = seq.size()
        # Initialize membrane state for batch
        # snntorch API may accept batch_size or nothing; use try/except to be robust
        mem1 = self.lif1.init_leaky()

        out_acc = torch.zeros(batch, self.fc2.out_features, device=seq.device)
        spike_rec = []

        for t in range(T):
            x_t = seq[t]                      # [batch, obs_dim]
            h1 = self.fc1(x_t)                # current input passed each timestep
            spk1, mem1 = self.lif1(h1, mem1)  # spk1: [batch, hidden_dim]
            logits_t = self.fc2(spk1.float()) # [batch, action_dim]
            out_acc += logits_t
            spike_rec.append(spk1.detach().cpu())

        # Average logits across time to reduce variance
        logits = out_acc / float(T)

        # Optional clamping for numerical stability
        logits = torch.clamp(logits, -20.0, 20.0)
        action_probs = self.softmax(logits)  # [batch, action_dim]

        return action_probs, spike_rec
