import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate
import numpy as np
from collections import deque
import random

class QNetworkSNN(nn.Module):
    def __init__(self, obs_dim, hidden_dim, action_dim, beta=0.9, time_steps=10, spike_grad=surrogate.fast_sigmoid()):
        super().__init__()
        self.time_steps = time_steps
        self.obs_dim = obs_dim
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, obs_seq):
        batch_size = obs_seq.size(0)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        q_acc = torch.zeros(batch_size, self.fc3.out_features, device=obs_seq.device)
        for t in range(self.time_steps):
            x = obs_seq[:,t,:]
            h1 = self.fc1(x)
            spk1, mem1 = self.lif1(h1, mem1)
            h2 = self.fc2(spk1.float())
            spk2, mem2 = self.lif2(h2, mem2)
            q_t = self.fc3(spk2.float())
            q_acc += q_t
        q_values = q_acc / float(self.time_steps)
        return q_values

class PolicyNetworkSNN(nn.Module):
    def __init__(self, obs_dim, hidden_dim, action_dim, beta=0.9, time_steps=10, spike_grad=surrogate.fast_sigmoid()):
        super().__init__()
        self.time_steps = time_steps
        self.obs_dim = obs_dim
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, obs_seq):
        batch_size = obs_seq.size(0)
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()
        logits_acc = torch.zeros(batch_size, self.fc3.out_features, device=obs_seq.device)
        for t in range(self.time_steps):
            x = obs_seq[:,t,:]
            h1 = self.fc1(x)
            spk1, mem1 = self.lif1(h1, mem1)
            h2 = self.fc2(spk1.float())
            spk2, mem2 = self.lif2(h2, mem2)
            logits_t = self.fc3(spk2.float())
            logits_acc += logits_t
        logits = logits_acc / float(self.time_steps)
        logits = torch.clamp(logits, -20.0, 20.0)
        return logits
    
    def get_action_probs(self, obs_seq, temperature=1.0):
        logits = self.forward(obs_seq) / temperature
        probs = F.softmax(logits, dim=-1)
        return probs

class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state_seq, action, reward, next_state_seq, done):
        self.buffer.append((state_seq, action, reward, next_state_seq, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones)
        )
    
    def __len__(self):
        return len(self.buffer)

class SACSNAgent:
    def __init__(
        self,
        env,
        history_len=10,
        lr=3e-4,
        gamma=0.99,
        tau=0.005,
        alpha=0.2,
        device=None,
        hidden_dim=128,
        buffer_size=100000,
        batch_size=256,
        update_frequency=1,
        target_update_frequency=1,
        beta=0.9,
        time_steps=10,
        spike_grad=surrogate.fast_sigmoid(),
    ):
        self.env = env
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history_len = time_steps
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.update_frequency = update_frequency
        self.target_update_frequency = target_update_frequency
        self.time_steps = time_steps
        
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        
        self.q1 = QNetworkSNN(obs_dim, hidden_dim, action_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        self.q2 = QNetworkSNN(obs_dim, hidden_dim, action_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        self.q1_target = QNetworkSNN(obs_dim, hidden_dim, action_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        self.q2_target = QNetworkSNN(obs_dim, hidden_dim, action_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        self.q1_target.load_state_dict(self.q1.state_dict())
        self.q2_target.load_state_dict(self.q2.state_dict())
        
        self.policy = PolicyNetworkSNN(obs_dim, hidden_dim, action_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        
        self.q1_optimizer = torch.optim.Adam(self.q1.parameters(), lr=lr)
        self.q2_optimizer = torch.optim.Adam(self.q2.parameters(), lr=lr)
        self.policy_optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        
        self.replay_buffer = ReplayBuffer(capacity=buffer_size)
        
        self.update_step = 0
        self.obs_history = deque(maxlen=time_steps)
        self.model = self.policy
    
    def _prepare_observation(self, state):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        self.obs_history.append(state_t)
        if len(self.obs_history) < self.time_steps:
            pad = [self.obs_history[0]] * (self.time_steps - len(self.obs_history))
            seq = pad + list(self.obs_history)
        else:
            seq = list(self.obs_history)
        seq = torch.stack(seq, dim=0)
        return seq.unsqueeze(0)
    
    def select_action(self, state, training=False):
        obs_seq = self._prepare_observation(state)
        if training:
            logits = self.policy(obs_seq)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()
            return action.item(), log_prob, entropy
        else:
            logits = self.policy(obs_seq)
            probs = F.softmax(logits, dim=-1)
            return torch.argmax(probs, dim=-1).item()
    
    def update(self, batch_size=None):
        if len(self.replay_buffer) < self.batch_size:
            return {}
        
        batch_size = batch_size or self.batch_size
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        with torch.no_grad():
            next_logits = self.policy(next_states)
            next_probs = F.softmax(next_logits, dim=-1)
            q1_next = self.q1_target(next_states)
            q2_next = self.q2_target(next_states)
            q_next = torch.min(q1_next, q2_next)
            next_log_probs = torch.log(next_probs + 1e-8)
            next_values = (next_probs * (q_next - self.alpha * next_log_probs)).sum(dim=1)
            target_q = rewards + self.gamma * (1 - dones) * next_values
        
        q1_current = self.q1(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_current = self.q2(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        q1_loss = F.mse_loss(q1_current, target_q)
        q2_loss = F.mse_loss(q2_current, target_q)
        
        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()
        
        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()
        
        logits = self.policy(states)
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs + 1e-8)
        q1_vals = self.q1(states)
        policy_loss = (probs * (self.alpha * log_probs - q1_vals)).sum(dim=1).mean()
        
        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        self.policy_optimizer.step()
        
        if self.update_step % self.target_update_frequency == 0:
            for param, target_param in zip(self.q1.parameters(), self.q1_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.q2.parameters(), self.q2_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        self.update_step += 1
        
        return {
            'q1_loss': q1_loss.item(),
            'q2_loss': q2_loss.item(),
            'policy_loss': policy_loss.item(),
        }
    
    def train(self, episodes=500, max_steps=500, log_interval=10, warmup_steps=1000):
        episode_rewards = []
        step_count = 0
        
        for episode in range(1, episodes + 1):
            state, _ = self.env.reset()
            self.obs_history.clear()
            episode_reward = 0
            terminated = False
            truncated = False
            step = 0
            
            while not (terminated or truncated):
                if step_count < warmup_steps:
                    action = self.env.action_space.sample()
                    obs_seq = self._prepare_observation(state)
                    logits = self.policy(obs_seq)
                    dist = torch.distributions.Categorical(logits=logits)
                    log_prob = dist.log_prob(torch.tensor(action, device=self.device))
                    entropy = dist.entropy()
                else:
                    action, log_prob, entropy = self.select_action(state, training=True)
                
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                
                state_seq = np.array([s.cpu().numpy() for s in self.obs_history])
                self._prepare_observation(next_state)
                next_seq = np.array([s.cpu().numpy() for s in self.obs_history])
                
                state_seq = self._prepare_observation(state).squeeze(0).cpu().numpy()
                next_state_seq = self._prepare_observation(next_state).squeeze(0).cpu().numpy()
                self.replay_buffer.push(state_seq, action, reward, next_state_seq, terminated or truncated)

                
                if step_count >= warmup_steps and step_count % self.update_frequency == 0:
                    update_info = self.update()
                
                state = next_state
                episode_reward += reward
                step_count += 1
                step += 1
                
                if step >= max_steps:
                    break
            
            episode_rewards.append(episode_reward)
            
            if episode % log_interval == 0:
                avg_reward = sum(episode_rewards[-log_interval:]) / log_interval
                print(f"Episode {episode}/{episodes} - Avg Reward: {avg_reward:.2f} (Steps: {step_count})")
        
        return episode_rewards


