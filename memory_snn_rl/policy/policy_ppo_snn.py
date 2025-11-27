# policy_ppo_snn.py
"""
Proximal Policy Optimization (PPO) with Spiking Neural Networks using snntorch.
Converts standard PPO to use spiking neural networks with LIF neurons.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import snntorch as snn
from snntorch import surrogate
import numpy as np
from collections import deque


class PolicyNetworkSNN(nn.Module):
    """Spiking Policy network (actor) for PPO."""
    def __init__(self, obs_dim, hidden_dim, action_dim, beta=0.9, time_steps=10, spike_grad=surrogate.fast_sigmoid()):
        super().__init__()
        self.time_steps = time_steps
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, obs_seq):
        """
        obs_seq: [T, batch, obs_dim]
        Returns: logits [batch, action_dim]
        """
        T, batch_size, _ = obs_seq.size()

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        logits_acc = torch.zeros(batch_size, self.fc3.out_features, device=obs_seq.device)

        for t in range(T):
            x = obs_seq[t]  # [batch, obs_dim]

            h1 = self.fc1(x)
            spk1, mem1 = self.lif1(h1, mem1)

            h2 = self.fc2(spk1.float())
            spk2, mem2 = self.lif2(h2, mem2)

            logits_t = self.fc3(spk2.float())
            logits_acc += logits_t

        logits = logits_acc / float(T)
        return torch.clamp(logits, -20.0, 20.0)



class ValueNetworkSNN(nn.Module):
    """Spiking Value network (critic) for PPO."""
    def __init__(self, obs_dim, hidden_dim, beta=0.9, time_steps=10, spike_grad=surrogate.fast_sigmoid()):
        super().__init__()
        self.time_steps = time_steps
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.lif1 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.lif2 = snn.Leaky(beta=beta, spike_grad=spike_grad)
        self.fc3 = nn.Linear(hidden_dim, 1)  # Single value output
        
    def forward(self, obs_seq):
        """
        obs_seq: [T, batch, obs_dim]
        Returns: values [batch]
        """
        T, batch_size, _ = obs_seq.size()

        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        value_acc = torch.zeros(batch_size, 1, device=obs_seq.device)

        for t in range(T):
            x = obs_seq[t]

            h1 = self.fc1(x)
            spk1, mem1 = self.lif1(h1, mem1)

            h2 = self.fc2(spk1.float())
            spk2, mem2 = self.lif2(h2, mem2)

            value_t = self.fc3(spk2.float())
            value_acc += value_t

        values = value_acc / float(T)
        return values.squeeze(-1)



class PPOSNAgent:
    """
    Proximal Policy Optimization agent with Spiking Neural Networks.
    Uses LIF neurons from snntorch instead of standard ReLU activations.
    """
    def __init__(
        self,
        env,
        history_len=10,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        device=None,
        hidden_dim=128,
        beta=0.9,
        time_steps=10,
        spike_grad=surrogate.fast_sigmoid(),
        max_grad_norm=0.5,
        update_epochs=4,
        batch_size=64,
    ):
        self.env = env
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history_len = history_len
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.update_epochs = update_epochs
        self.batch_size = batch_size
        
        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        
        # Spiking Policy network (actor)
        self.policy = PolicyNetworkSNN(obs_dim, hidden_dim, action_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        
        # Spiking Value network (critic)
        self.value_net = ValueNetworkSNN(obs_dim, hidden_dim, beta=beta, time_steps=time_steps, spike_grad=spike_grad).to(self.device)
        
        # Optimizer (shared or separate)
        self.optimizer = torch.optim.Adam(
            list(self.policy.parameters()) + list(self.value_net.parameters()),
            lr=lr
        )
        
        # Storage for trajectories
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.dones = []
        
        # For compatibility with gym_env_wrapper interface
        self.obs_history = deque(maxlen=history_len)
        self.model = self.policy  # Alias for compatibility
    
    def _prepare_observation(self, state):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        self.obs_history.append(state_t)

        # Build sequence of last history_len frames
        seq = list(self.obs_history)
        while len(seq) < self.history_len:
            seq.insert(0, seq[0])

        obs_seq = torch.stack(seq)          # [T, obs_dim]
        obs_seq = obs_seq.unsqueeze(1)      # [T, 1, obs_dim]
        return obs_seq

    
    def select_action(self, state, training=False):
        obs_seq = self._prepare_observation(state)

        if training:
            logits = self.policy(obs_seq)
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            log_prob = dist.log_prob(action)
            entropy = dist.entropy()

            value = self.value_net(obs_seq)

            return action.item(), log_prob, entropy, value.squeeze()

        else:
            logits = self.policy(obs_seq)
            probs = F.softmax(logits, dim=-1)
            return torch.argmax(probs, dim=-1).item()

    
    def compute_gae(self, rewards, values, next_value, dones):
        """
        Compute Generalized Advantage Estimation (GAE).
        """
        advantages = []
        gae = 0
        next_value = next_value.item()
        
        for step in reversed(range(len(rewards))):
            if dones[step]:
                delta = rewards[step] - values[step].item()
                gae = delta
            else:
                delta = rewards[step] + self.gamma * next_value - values[step].item()
                gae = delta + self.gamma * self.gae_lambda * gae
            
            advantages.insert(0, gae)
            next_value = values[step].item()
        
        advantages = torch.tensor(advantages, dtype=torch.float32, device=self.device)
        # values is already a tensor, so use it directly
        if isinstance(values, torch.Tensor):
            returns = advantages + values
        else:
            returns = advantages + torch.tensor(values, dtype=torch.float32, device=self.device)
        
        return advantages, returns
    
    def update(self):
        """
        Update policy and value networks using PPO algorithm.
        """
        if len(self.states) == 0:
            return {}
        
         # Convert to tensors and detach from computation graph
        states = torch.stack(self.states)   # shape: [N, T, 1, obs_dim]
        states = states.squeeze(2)          # [N, T, obs_dim]
        states = states.permute(1,0,2)      # [T, N, obs_dim]

        actions = torch.stack(self.actions).to(self.device)
        # Detach old_log_probs to prevent graph issues across multiple epochs
        old_log_probs = torch.stack(self.log_probs).detach().to(self.device)
        old_values = torch.tensor(self.values, dtype=torch.float32, device=self.device).detach()
        rewards = torch.tensor(self.rewards, dtype=torch.float32, device=self.device)
        dones = torch.tensor(self.dones, dtype=torch.float32, device=self.device)
        
        # Compute advantages and returns
        # Get value for the last state (if episode didn't end)
        if not dones[-1]:
            last_state = states[-1:].to(self.device)
            next_value = self.value_net(last_state)
        else:
            next_value = torch.tensor([0.0], device=self.device)
        
        advantages, returns = self.compute_gae(rewards, old_values, next_value, dones)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Update for multiple epochs
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        
        # Create indices for batching
        indices = np.arange(len(states))
        
        for epoch in range(self.update_epochs):
            np.random.shuffle(indices)
            
            for start in range(0, len(states), self.batch_size):
                end = start + self.batch_size
                batch_indices = indices[start:end]
                
                batch_states = states[:, batch_indices]  # [T, B, obs_dim]
                batch_actions = actions[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]
                
                # Get current policy predictions
                logits = self.policy(batch_states)
                dist = torch.distributions.Categorical(logits=logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy()
                
                # Get current value predictions
                new_values = self.value_net(batch_states)
                
                # Compute policy loss (clipped PPO objective)
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Compute value loss
                value_loss = F.mse_loss(new_values, batch_returns)
                
                # Compute entropy loss
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Update
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(self.policy.parameters()) + list(self.value_net.parameters()),
                    self.max_grad_norm
                )
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
        
        # Clear storage
        self.states.clear()
        self.actions.clear()
        self.rewards.clear()
        self.log_probs.clear()
        self.values.clear()
        self.dones.clear()
        
        return {
            'policy_loss': total_policy_loss / (self.update_epochs * (len(states) // self.batch_size + 1)),
            'value_loss': total_value_loss / (self.update_epochs * (len(states) // self.batch_size + 1)),
            'entropy': total_entropy / (self.update_epochs * (len(states) // self.batch_size + 1)),
        }
    
    def train(self, episodes=500, max_steps=500, log_interval=10, update_frequency=2048):
        """
        Train the Spiking PPO agent.
        Uses on-policy learning with trajectory collection.
        """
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
                # Select action
                action, log_prob, entropy, value = self.select_action(state, training=True)
                
                # Take step in environment
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                
                # Store transition
                self.states.append(self._prepare_observation(state))
                self.actions.append(torch.tensor(action, dtype=torch.long, device=self.device))
                self.rewards.append(reward)
                self.log_probs.append(log_prob)
                self.values.append(value.item())
                self.dones.append(terminated or truncated)
                
                state = next_state
                episode_reward += reward
                step_count += 1
                step += 1
                
                # Update if we have enough samples
                if len(self.states) >= update_frequency:
                    update_info = self.update()
                
                if step >= max_steps:
                    break
            
            # Update at end of episode if we have samples
            if len(self.states) > 0:
                update_info = self.update()
            
            episode_rewards.append(episode_reward)
            
            if episode % log_interval == 0:
                avg_reward = sum(episode_rewards[-log_interval:]) / log_interval
                print(f"Episode {episode}/{episodes} - Avg Reward: {avg_reward:.2f} (Steps: {step_count})")
        
        return episode_rewards


if __name__ == "__main__":
    import gymnasium as gym
    
    env = gym.make("CartPole-v1")
    agent = PPOSNAgent(
        env,
        history_len=10,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        hidden_dim=128,
        time_steps=10,
        update_epochs=4,
        batch_size=64,
    )
    
    print("Starting Spiking PPO training...")
    rewards = agent.train(episodes=500)
    
    # Evaluation
    observation, info = env.reset()
    agent.policy.eval()
    agent.value_net.eval()
    agent.obs_history.clear()
    terminated = False
    truncated = False
    total_reward = 0
    
    while not (terminated or truncated):
        action = agent.select_action(observation, training=False)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
    
    print("Evaluation total reward:", total_reward)
    env.close()

