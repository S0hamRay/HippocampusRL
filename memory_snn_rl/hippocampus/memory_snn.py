import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate

beta = 0.5
spike_grad = surrogate.fast_sigmoid()

class MemorySNN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(MemorySNN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)
        self.leaky1 = snn.Leaky(beta=beta, init_hidden=True, spike_grad=spike_grad)
        self.leaky2 = snn.Leaky(beta=beta, init_hidden=True, spike_grad=spike_grad)

    def _ensure_state(self, layer, input_):
        if not hasattr(layer, "mem") or layer.mem is None or layer.mem.shape != input_.shape:
            layer.mem = torch.zeros_like(input_)
        if not hasattr(layer, "spk") or layer.spk is None or layer.spk.shape != input_.shape:
            layer.spk = torch.zeros_like(input_)
        if not hasattr(layer, "reset") or layer.reset is None or layer.reset.shape != input_.shape:
            layer.reset = torch.zeros_like(input_)
        if not hasattr(layer, "hidden") or layer.hidden is None or layer.hidden.shape != input_.shape:
            layer.hidden = torch.zeros_like(input_)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        self._ensure_state(self.leaky1, x)
        x = self.fc1(x)
        x = self.leaky1(x)
        x = self.fc2(x)
        self._ensure_state(self.leaky2, x)
        x = self.leaky2(x)
        x = self.fc3(x)
        return x

    def reset(self):
        for layer in [self.leaky1, self.leaky2]:
            if hasattr(layer, "mem"):
                layer.mem = None
            if hasattr(layer, "spk"):
                layer.spk = None
            if hasattr(layer, "hidden"):
                layer.hidden = None
            if hasattr(layer, "reset"):
                layer.reset = None
            if hasattr(layer, "refrac_count"):
                layer.refrac_count = None

    def detach_hidden(self):
        for layer in [self.leaky1, self.leaky2]:
            if hasattr(layer, "mem") and layer.mem is not None:
                layer.mem = layer.mem.detach()
            if hasattr(layer, "spk") and layer.spk is not None:
                layer.spk = layer.spk.detach()
            if hasattr(layer, "hidden") and layer.hidden is not None:
                layer.hidden = layer.hidden.detach()
            if hasattr(layer, "reset") and layer.reset is not None:
                layer.reset = layer.reset.detach()
            if hasattr(layer, "threshold") and isinstance(layer.threshold, torch.Tensor):
                layer.threshold = layer.threshold.detach()
            if hasattr(layer, "refrac_count") and layer.refrac_count is not None:
                try:
                    layer.refrac_count = layer.refrac_count.detach()
                except Exception:
                    layer.refrac_count = None

    def get_spikes(self):
        return (self.leaky1.get_spikes(), self.leaky2.get_spikes())

    def get_hidden1(self):
        return self.leaky1.hidden

    def get_hidden2(self):
        return self.leaky2.hidden
