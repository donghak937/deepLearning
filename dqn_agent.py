"""
DQN 에이전트 - 숫자야구를 학습하는 딥러닝 모델
"""
import random
import numpy as np
from collections import deque
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class DQNNetwork(nn.Module):
    """Deep Q-Network 신경망"""
    
    def __init__(self, state_size: int, action_size: int, hidden_sizes: List[int] = [512, 256, 128]):
        super(DQNNetwork, self).__init__()
        
        layers = []
        input_size = state_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            input_size = hidden_size
        
        self.feature_layers = nn.Sequential(*layers)
        self.output_layer = nn.Linear(hidden_sizes[-1], action_size)
    
    def forward(self, x):
        features = self.feature_layers(x)
        q_values = self.output_layer(features)
        return q_values


class ReplayBuffer:
    """경험 재생 버퍼"""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done, valid_mask):
        self.buffer.append((state, action, reward, next_state, done, valid_mask))
    
    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, valid_masks = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            np.array(valid_masks)
        )
    
    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN 에이전트"""
    
    def __init__(
        self,
        state_size: int,
        action_size: int,
        learning_rate: float = 0.001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        buffer_size: int = 100000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        device: str = None
    ):
        self.state_size = state_size
        self.action_size = action_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # 디바이스 설정
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Using device: {self.device}")
        
        # 네트워크 초기화
        self.policy_net = DQNNetwork(state_size, action_size).to(self.device)
        self.target_net = DQNNetwork(state_size, action_size).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # 옵티마이저
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # 리플레이 버퍼
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        # 학습 카운터
        self.update_count = 0
    
    def select_action(self, state: List[float], valid_mask: List[int], training: bool = True) -> int:
        """
        액션 선택 (epsilon-greedy with valid action masking)
        
        Args:
            state: 현재 상태
            valid_mask: 유효한 액션 마스크 (1: 유효, 0: 무효)
            training: 학습 모드 여부
            
        Returns:
            선택된 액션 인덱스
        """
        valid_indices = [i for i, v in enumerate(valid_mask) if v == 1]
        
        if not valid_indices:
            return random.randint(0, self.action_size - 1)
        
        # Epsilon-greedy
        if training and random.random() < self.epsilon:
            return random.choice(valid_indices)
        
        # Q-value 기반 선택
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(state_tensor).squeeze(0)
            
            # 무효한 액션에 매우 낮은 Q값 부여
            mask_tensor = torch.FloatTensor(valid_mask).to(self.device)
            masked_q_values = q_values.clone()
            masked_q_values[mask_tensor == 0] = float('-inf')
            
            return masked_q_values.argmax().item()
    
    def store_experience(self, state, action, reward, next_state, done, valid_mask):
        """경험 저장"""
        self.replay_buffer.push(state, action, reward, next_state, done, valid_mask)
    
    def train_step(self) -> float:
        """한 스텝 학습"""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        
        # 배치 샘플링
        states, actions, rewards, next_states, dones, valid_masks = \
            self.replay_buffer.sample(self.batch_size)
        
        # 텐서 변환
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        valid_masks = torch.FloatTensor(valid_masks).to(self.device)
        
        # 현재 Q값
        current_q = self.policy_net(states).gather(1, actions).squeeze(1)
        
        # 타겟 Q값 (Double DQN)
        with torch.no_grad():
            # 정책 네트워크로 최적 액션 선택
            next_q_policy = self.policy_net(next_states)
            next_q_policy[valid_masks == 0] = float('-inf')
            next_actions = next_q_policy.argmax(1, keepdim=True)
            
            # 타겟 네트워크로 Q값 평가
            next_q_target = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            target_q = rewards + (1 - dones) * self.gamma * next_q_target
        
        # 손실 계산 및 역전파
        loss = F.smooth_l1_loss(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        # 타겟 네트워크 업데이트
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        return loss.item()
    
    def decay_epsilon(self):
        """엡실론 감소"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save(self, path: str):
        """모델 저장"""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'update_count': self.update_count
        }, path)
        print(f"모델 저장 완료: {path}")
    
    def load(self, path: str):
        """모델 로드"""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.update_count = checkpoint['update_count']
        print(f"모델 로드 완료: {path}")


class SmartDQNAgent(DQNAgent):
    """
    더 똑똑한 DQN 에이전트
    - 후보 필터링 로직 내장
    - 휴리스틱 기반 초기 추측
    """
    
    def select_action_smart(self, state: List[float], valid_mask: List[int], 
                           candidates: List[Tuple[int, ...]], 
                           all_numbers: List[Tuple[int, ...]], 
                           training: bool = True) -> int:
        """
        스마트한 액션 선택
        - 첫 추측은 정보량이 많은 숫자 선택
        - 이후는 DQN 기반 선택
        """
        valid_indices = [i for i, v in enumerate(valid_mask) if v == 1]
        
        if not valid_indices:
            return random.randint(0, self.action_size - 1)
        
        # 첫 추측: 정보 이론적으로 좋은 시작점
        if len(candidates) == len(all_numbers):
            # 0123, 4567, 1234 등 다양한 숫자가 포함된 조합
            good_starts = [(1, 2, 3, 4), (0, 1, 2, 3), (5, 6, 7, 8)]
            for start in good_starts:
                if start in all_numbers:
                    idx = all_numbers.index(start)
                    if idx in valid_indices:
                        return idx
        
        # 기본 DQN 선택
        return self.select_action(state, valid_mask, training)


if __name__ == "__main__":
    # 테스트
    state_size = 512
    action_size = 5040  # 10P4
    
    agent = DQNAgent(state_size, action_size)
    print(f"Policy Network: {agent.policy_net}")
    print(f"Total parameters: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
