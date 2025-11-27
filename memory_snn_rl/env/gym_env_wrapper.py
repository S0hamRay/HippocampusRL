import torch
import torch.nn.functional as F
import gymnasium as gym
import sys
import os
import time
from collections import deque
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.join(current_dir, '..', '..')
sys.path.append(parent_dir)
from memory_snn_rl.hippocampus.memory_snn import MemorySNN
from memory_snn_rl.policy.policy_snn import PolicySNN
from memory_snn_rl.policy.benchline_nn import SACAgent
from memory_snn_rl.policy.policy_sac_snn import SACSNAgent
from memory_snn_rl.policy.policy_ppo_snn import PPOSNAgent

def normalize_cartpole(obs, gain=10.0):
    """
    Normalize and scale observations into a more suitable range for SNN currents.
    Returns tensor in same device as input.
    """
    # obs is a 1D tensor
    obs_scaled = obs.clone()
    obs_scaled[0] = (obs[0] + 4.8) / (2 * 4.8)    # cart pos
    obs_scaled[1] = (obs[1] + 5.0) / 10.0         # cart vel (assumed)
    obs_scaled[2] = (obs[2] + 0.418) / (2 * 0.418)# pole angle
    obs_scaled[3] = (obs[3] + 5.0) / 10.0         # pole ang vel
    obs_scaled = torch.clamp(obs_scaled, 0.0, 1.0)
    # scale up so LIF neurons receive sizeable currents
    return obs_scaled * gain

class CartPoleAgent:
    def __init__(self, env, history_len=10, lr=1e-3, gamma=0.99, device=None,
                 hidden_dim=128, entropy_coef=0.01, grad_clip=1.0, agent_type='sac_snn',
                 beta=0.9, time_steps=10):
        """
        agent_type: 'snn' (PolicySNN with REINFORCE), 'sac' (standard SAC), 'sac_snn' (spiking SAC), or 'ppo_snn' (spiking PPO)
        """
        self.env = env
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history_len = history_len
        self.gamma = gamma
        self.entropy_coef = entropy_coef
        self.grad_clip = grad_clip
        self.agent_type = agent_type

        obs_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n

        # Choose agent type
        if agent_type == 'snn':
            # PolicySNN with REINFORCE (on-policy)
            self.model = PolicySNN(
                obs_dim,
                hidden_dim,
                action_dim,
                beta=beta,
            ).to(self.device)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
            self.use_sac = False
            self.use_ppo = False
        elif agent_type == 'sac':
            # Standard SAC (off-policy, standard neural networks)
            self.model = SACAgent(
                env=env,
                history_len=history_len,
                lr=lr,
                gamma=gamma,
                device=device,
                hidden_dim=hidden_dim,
                alpha=entropy_coef,
            )
            self.use_sac = True
            self.use_ppo = False
        elif agent_type == 'sac_snn':
            # Spiking SAC (off-policy, spiking neural networks)
            self.model = SACSNAgent(
                env=env,
                history_len=history_len,
                lr=lr,
                gamma=gamma,
                device=device,
                hidden_dim=hidden_dim,
                alpha=entropy_coef,
                beta=beta,
                time_steps=time_steps,
            )
            self.use_sac = True
            self.use_ppo = False
        elif agent_type == 'ppo_snn':
            # Spiking PPO (on-policy, spiking neural networks)
            self.model = PPOSNAgent(
                env=env,
                history_len=history_len,
                lr=lr,
                gamma=gamma,
                device=device,
                hidden_dim=hidden_dim,
                entropy_coef=entropy_coef,
                beta=beta,
                time_steps=time_steps,
            )
            self.use_sac = False  # PPO is on-policy but has its own training loop
            self.use_ppo = True
        else:
            raise ValueError(f"Unknown agent_type: {agent_type}. Choose 'snn', 'sac', 'sac_snn', or 'ppo_snn'")
        
        self.obs_history = deque(maxlen=history_len)

    def _prepare_sequence(self, state):
        # state: numpy array
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        state_scaled = normalize_cartpole(state_t)   # already scaled
        # push latest observation onto history
        self.obs_history.append(state_scaled)
        # pad with zeros if needed (older frames)
        while len(self.obs_history) < self.history_len:
            self.obs_history.appendleft(torch.zeros_like(state_scaled))
        # create sequence shape [T, 1, obs_dim]
        seq = torch.stack(list(self.obs_history))   # [T, obs_dim]
        seq = seq.unsqueeze(1)                      # [T, batch=1, obs_dim]
        return seq

    def select_action(self, state, training=False):
        """
        If training: returns (action:int, log_prob:Tensor, entropy:Tensor) or (action, log_prob, entropy, value) for PPO
        If eval: returns action:int
        """
        if self.use_sac:
            # SAC-based agents (SACAgent or SACSNAgent)
            return self.model.select_action(state, training=training)
        elif self.use_ppo:
            # PPO agent (handles its own interface)
            # Note: PPO's train method calls its own select_action internally,
            # so this is mainly for evaluation
            return self.model.select_action(state, training=training)
        else:
            # PolicySNN (on-policy REINFORCE)
            seq = self._prepare_sequence(state)  # [T, 1, obs_dim]
            action_probs, _ = self.model(seq)    # [batch=1, action_dim]
            probs = action_probs.squeeze(0)      # [action_dim]

            if training:
                dist = torch.distributions.Categorical(probs=probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
                entropy = dist.entropy()
                return action.item(), log_prob, entropy
            else:
                # deterministic action for evaluation
                return torch.argmax(probs).item()

    def _compute_returns(self, rewards):
        returns = []
        G = 0.0
        for r in reversed(rewards):
            G = r + self.gamma * G
            returns.insert(0, G)
        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)
        # normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        return returns

    def train(self, episodes=500, max_steps=500, log_interval=10):
        """
        Train the agent.
        - For SAC-based agents: Uses off-policy learning with experience replay
        - For PPO: Uses on-policy learning with clipped objective
        - For PolicySNN: Uses on-policy REINFORCE
        """
        if self.use_sac:
            # SAC-based agents handle their own training loop
            return self.model.train(episodes=episodes, max_steps=max_steps, log_interval=log_interval)
        elif self.use_ppo:
            # PPO agent handles its own training loop
            return self.model.train(episodes=episodes, max_steps=max_steps, log_interval=log_interval)
        else:
            # PolicySNN with REINFORCE (on-policy)
            episode_rewards = []
            torch.autograd.set_detect_anomaly(False)
            for episode in range(1, episodes + 1):
                state, _ = self.env.reset()
                self.obs_history.clear()
                log_probs = []
                entropies = []
                rewards = []
                terminated = False
                truncated = False
                step = 0
                while not (terminated or truncated):
                    action, log_prob, entropy = self.select_action(state, training=True)
                    next_state, reward, terminated, truncated, _ = self.env.step(action)
                    log_probs.append(log_prob)
                    entropies.append(entropy)
                    rewards.append(reward)
                    state = next_state
                    step += 1
                    if step >= max_steps:
                        break

                if not log_probs:
                    episode_rewards.append(0.0)
                    continue

                returns = self._compute_returns(rewards)    # [T]
                log_probs_tensor = torch.stack(log_probs)   # [T]
                entropies_tensor = torch.stack(entropies)   # [T]

                # Policy loss (REINFORCE) with entropy regularization
                policy_loss = -(log_probs_tensor * returns).sum()
                entropy_loss = -self.entropy_coef * entropies_tensor.sum()
                loss = policy_loss + entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

                episode_total = float(sum(rewards))
                episode_rewards.append(episode_total)
                if episode % log_interval == 0:
                    avg_reward = sum(episode_rewards[-log_interval:]) / log_interval
                    print(f"Episode {episode}/{episodes} - Avg Reward: {avg_reward:.2f}")

            return episode_rewards

if __name__ == "__main__":
    env = gym.make("CartPole-v1")
    
    # Choose agent type: 'snn', 'sac', 'sac_snn', or 'ppo_snn'
    agent_type = 'sac'  # Change this to switch between agents
    
    agent = CartPoleAgent(env,
                         history_len=10,
                         lr=5e-4,
                         gamma=0.99,
                         hidden_dim=128,
                         entropy_coef=0.01,
                         grad_clip=1.0,
                         agent_type=agent_type,
                         beta=0.9,
                         time_steps=10)
    
    print(f"Starting training with {agent_type} agent...")
    rewards = agent.train(episodes=500)
    
    # evaluation
    observation, info = env.reset()
    if agent.use_sac:
        agent.model.policy.eval()  # Set policy network to eval mode
        agent.model.obs_history.clear()  # Clear observation history
    elif agent.use_ppo:
        agent.model.policy.eval()  # Set policy network to eval mode
        agent.model.value_net.eval()  # Set value network to eval mode
        agent.model.obs_history.clear()  # Clear observation history
    else:
        agent.model.eval()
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
