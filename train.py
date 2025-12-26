"""
숫자야구 DQN 학습 스크립트
"""
import os
import random
import numpy as np
from datetime import datetime
from collections import deque

import torch
from tqdm import tqdm
import matplotlib.pyplot as plt

from game_env import NumberBaseballEnvForRL
from dqn_agent import DQNAgent, SmartDQNAgent


def set_seed(seed: int = 42):
    """재현성을 위한 시드 설정"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def train(
    num_episodes: int = 10000,
    save_freq: int = 1000,
    log_freq: int = 100,
    model_dir: str = "models",
    seed: int = 42
):
    """DQN 학습 메인 함수"""
    
    set_seed(seed)
    
    # 모델 저장 디렉토리 생성
    os.makedirs(model_dir, exist_ok=True)
    
    # 환경 및 에이전트 초기화
    env = NumberBaseballEnvForRL()
    agent = SmartDQNAgent(
        state_size=env.state_size,
        action_size=env.action_size,
        learning_rate=0.0005,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.9995,
        batch_size=128,
        target_update_freq=200
    )
    
    print(f"환경 초기화 완료")
    print(f"  - 상태 크기: {env.state_size}")
    print(f"  - 액션 크기: {env.action_size}")
    print(f"  - 디바이스: {agent.device}")
    
    # 학습 통계
    episode_rewards = []
    episode_attempts = []
    success_rates = deque(maxlen=100)
    losses = []
    
    best_avg_attempts = float('inf')
    
    # 학습 루프
    progress_bar = tqdm(range(num_episodes), desc="학습 중")
    
    for episode in progress_bar:
        state_dict = env.reset()
        state = env.get_state_tensor()
        valid_mask = env.get_valid_action_mask()
        
        episode_reward = 0
        episode_loss = 0
        steps = 0
        
        while not state_dict['done']:
            # 액션 선택
            action_idx = agent.select_action_smart(
                state, valid_mask, 
                env.candidates, env.all_possible_numbers,
                training=True
            )
            action = env.get_action_from_index(action_idx)
            
            # 환경 스텝
            next_state_dict, reward, done, info = env.step(action)
            next_state = env.get_state_tensor()
            next_valid_mask = env.get_valid_action_mask()
            
            # 경험 저장
            agent.store_experience(
                state, action_idx, reward, next_state, 
                float(done), next_valid_mask
            )
            
            # 학습
            loss = agent.train_step()
            episode_loss += loss
            
            state = next_state
            state_dict = next_state_dict
            valid_mask = next_valid_mask
            episode_reward += reward
            steps += 1
        
        # 에피소드 종료 후 처리
        agent.decay_epsilon()
        
        # 통계 기록
        episode_rewards.append(episode_reward)
        episode_attempts.append(env.attempts)
        success = 1 if info.get('success', False) else 0
        success_rates.append(success)
        if episode_loss > 0:
            losses.append(episode_loss / steps)
        
        # 로깅
        if (episode + 1) % log_freq == 0:
            avg_reward = np.mean(episode_rewards[-log_freq:])
            avg_attempts = np.mean(episode_attempts[-log_freq:])
            avg_success = np.mean(list(success_rates)) * 100
            
            progress_bar.set_postfix({
                'Reward': f'{avg_reward:.1f}',
                'Attempts': f'{avg_attempts:.2f}',
                'Success': f'{avg_success:.1f}%',
                'Epsilon': f'{agent.epsilon:.3f}'
            })
        
        # 모델 저장
        if (episode + 1) % save_freq == 0:
            avg_attempts = np.mean(episode_attempts[-save_freq:])
            
            # 체크포인트 저장
            checkpoint_path = os.path.join(model_dir, f"checkpoint_ep{episode+1}.pt")
            agent.save(checkpoint_path)
            
            # 최고 성능 모델 저장
            if avg_attempts < best_avg_attempts:
                best_avg_attempts = avg_attempts
                best_path = os.path.join(model_dir, "best_model.pt")
                agent.save(best_path)
                print(f"\n새로운 최고 기록! 평균 시도 횟수: {avg_attempts:.2f}")
    
    # 최종 모델 저장
    final_path = os.path.join(model_dir, "final_model.pt")
    agent.save(final_path)
    
    # 학습 결과 시각화
    plot_training_results(episode_rewards, episode_attempts, losses, model_dir)
    
    return agent, episode_rewards, episode_attempts


def plot_training_results(rewards, attempts, losses, save_dir):
    """학습 결과 시각화"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 이동 평균 계산
    window = 100
    
    # 1. 보상 그래프
    ax1 = axes[0, 0]
    ax1.plot(rewards, alpha=0.3, label='Episode Reward')
    if len(rewards) >= window:
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        ax1.plot(range(window-1, len(rewards)), moving_avg, label=f'{window}-Episode Average')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Reward')
    ax1.set_title('Episode Rewards')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 시도 횟수 그래프
    ax2 = axes[0, 1]
    ax2.plot(attempts, alpha=0.3, label='Attempts')
    if len(attempts) >= window:
        moving_avg = np.convolve(attempts, np.ones(window)/window, mode='valid')
        ax2.plot(range(window-1, len(attempts)), moving_avg, label=f'{window}-Episode Average')
    ax2.axhline(y=5, color='g', linestyle='--', label='Target (5 attempts)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Attempts')
    ax2.set_title('Attempts per Episode')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 손실 그래프
    ax3 = axes[1, 0]
    if losses:
        ax3.plot(losses, alpha=0.5)
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Loss')
        ax3.set_title('Training Loss')
        ax3.grid(True, alpha=0.3)
    
    # 4. 시도 횟수 분포
    ax4 = axes[1, 1]
    ax4.hist(attempts, bins=range(1, 12), edgecolor='black', alpha=0.7)
    ax4.set_xlabel('Attempts')
    ax4.set_ylabel('Frequency')
    ax4.set_title('Distribution of Attempts')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 저장
    save_path = os.path.join(save_dir, "training_results.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"학습 결과 그래프 저장: {save_path}")


def evaluate(agent, env, num_games: int = 100):
    """에이전트 평가"""
    print(f"\n{'='*50}")
    print(f"에이전트 평가 ({num_games} 게임)")
    print(f"{'='*50}")
    
    attempts_list = []
    successes = 0
    
    for game in range(num_games):
        state_dict = env.reset()
        state = env.get_state_tensor()
        valid_mask = env.get_valid_action_mask()
        
        while not state_dict['done']:
            action_idx = agent.select_action(state, valid_mask, training=False)
            action = env.get_action_from_index(action_idx)
            state_dict, _, done, info = env.step(action)
            state = env.get_state_tensor()
            valid_mask = env.get_valid_action_mask()
        
        attempts_list.append(env.attempts)
        if info.get('success', False):
            successes += 1
    
    print(f"성공률: {successes/num_games*100:.1f}%")
    print(f"평균 시도 횟수: {np.mean(attempts_list):.2f}")
    print(f"최소 시도: {min(attempts_list)}, 최대 시도: {max(attempts_list)}")
    print(f"시도 횟수 분포: {dict(zip(*np.unique(attempts_list, return_counts=True)))}")
    
    return attempts_list, successes / num_games


if __name__ == "__main__":
    # 학습 실행
    print("=" * 60)
    print("숫자야구 DQN 학습 시작")
    print("=" * 60)
    
    agent, rewards, attempts = train(
        num_episodes=5000,
        save_freq=500,
        log_freq=50,
        model_dir="models"
    )
    
    # 최종 평가
    env = NumberBaseballEnvForRL()
    evaluate(agent, env, num_games=100)
