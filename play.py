"""
학습된 모델로 숫자야구 플레이
"""
import os
import argparse
import torch

from game_env import NumberBaseballEnvForRL
from dqn_agent import SmartDQNAgent


def play_game(agent, env, verbose: bool = True):
    """한 게임 플레이"""
    state_dict = env.reset()
    state = env.get_state_tensor()
    valid_mask = env.get_valid_action_mask()
    
    if verbose:
        print("\n" + "="*50)
        print("[GAME] 숫자야구 게임 시작!")
        print(f"정답을 맞춰보세요! (AI가 {len(env.candidates)}개 후보 중에서 추측)")
        print("="*50)
    
    while not state_dict['done']:
        # AI 액션 선택
        action_idx = agent.select_action(state, valid_mask, training=False)
        action = env.get_action_from_index(action_idx)
        
        # 환경 스텝
        state_dict, reward, done, info = env.step(action)
        state = env.get_state_tensor()
        valid_mask = env.get_valid_action_mask()
        
        if verbose:
            guess_str = ''.join(map(str, action))
            strikes = info.get('strikes', env.history[-1][1] if env.history else 0)
            balls = info.get('balls', env.history[-1][2] if env.history else 0)
            
            print(f"\n[AI] 추측 #{env.attempts}: {guess_str}")
            print(f"   결과: {strikes} 스트라이크, {balls} 볼")
            
            if not done:
                print(f"   남은 후보: {len(env.candidates)}개")
    
    if verbose:
        print("\n" + "="*50)
        if info.get('success', False):
            print(f"[SUCCESS] 정답! AI가 {env.attempts}번 만에 맞춤!")
        else:
            print(f"[FAIL] 실패! 정답은 {''.join(map(str, env.secret))}였습니다.")
        print("="*50)
    
    return env.attempts, info.get('success', False)


def interactive_play():
    """사람과 AI가 함께 플레이"""
    env = NumberBaseballEnvForRL()
    
    print("\n" + "="*60)
    print("[GAME] 숫자야구 인터랙티브 모드")
    print("="*60)
    print("\n당신이 숫자를 정하면 AI가 맞춥니다!")
    print("AI의 추측에 대해 스트라이크(S)와 볼(B)을 입력하세요.")
    print("예: '2S1B' 또는 '2 1'\n")
    
    state_dict = env.reset()
    # 사용자가 정한 숫자는 비밀!
    env.secret = None
    
    print(f"AI가 추측을 시작합니다. (가능한 조합: {len(env.candidates)}개)")
    
    while not state_dict['done'] and env.attempts < env.max_attempts:
        # 첫 추측은 정보량이 많은 숫자
        if env.attempts == 0:
            guess = (1, 2, 3, 4)
        else:
            # 남은 후보 중 랜덤 선택 (학습된 모델 없이)
            import random
            guess = random.choice(env.candidates)
        
        guess_str = ''.join(map(str, guess))
        print(f"\n[AI] 추측 #{env.attempts + 1}: {guess_str}")
        
        # 사용자 입력 받기
        while True:
            try:
                result = input("   결과 (예: 2S1B): ").strip().upper()
                
                # 정답인 경우
                if '4S' in result or result == '4 0':
                    print("\n[SUCCESS] AI가 정답을 맞췄습니다!")
                    print(f"   총 {env.attempts + 1}번 만에 맞춤!")
                    return
                
                # 파싱
                if 'S' in result and 'B' in result:
                    strikes = int(result.split('S')[0])
                    balls = int(result.split('S')[1].replace('B', ''))
                elif ' ' in result:
                    parts = result.split()
                    strikes, balls = int(parts[0]), int(parts[1])
                else:
                    raise ValueError("형식 오류")
                
                if not (0 <= strikes <= 4 and 0 <= balls <= 4 and strikes + balls <= 4):
                    raise ValueError("범위 오류")
                
                break
            except (ValueError, IndexError):
                print("   [ERROR] 올바른 형식으로 입력하세요 (예: 2S1B 또는 2 1)")
        
        # 후보 필터링
        env.history.append((guess, strikes, balls))
        env.attempts += 1
        env._filter_candidates(guess, strikes, balls)
        
        print(f"   남은 후보: {len(env.candidates)}개")
        
        if len(env.candidates) == 0:
            print("\n[ERROR] 가능한 후보가 없습니다!")
            print("   입력한 결과가 일관성이 없을 수 있습니다.")
            return
        
        if len(env.candidates) == 1:
            final = ''.join(map(str, env.candidates[0]))
            print(f"\n[ANSWER] 정답은 {final}입니다!")
            return
    
    print("\n[TIMEOUT] 최대 시도 횟수 초과!")


def benchmark(agent, env, num_games: int = 1000):
    """에이전트 벤치마크"""
    print("\n" + "="*60)
    print(f"[BENCHMARK] 벤치마크 테스트 ({num_games} 게임)")
    print("="*60)
    
    from collections import Counter
    import time
    
    attempts_counter = Counter()
    total_attempts = 0
    successes = 0
    
    start_time = time.time()
    
    for i in range(num_games):
        attempts, success = play_game(agent, env, verbose=False)
        attempts_counter[attempts] += 1
        total_attempts += attempts
        if success:
            successes += 1
        
        if (i + 1) % 100 == 0:
            print(f"  진행: {i+1}/{num_games} ({(i+1)/num_games*100:.0f}%)")
    
    elapsed = time.time() - start_time
    
    print("\n[RESULT] 결과:")
    print(f"  성공률: {successes/num_games*100:.2f}%")
    print(f"  평균 시도: {total_attempts/num_games:.3f}")
    print(f"  소요 시간: {elapsed:.2f}초 ({num_games/elapsed:.1f} games/sec)")
    
    print("\n[STATS] 시도 횟수 분포:")
    for attempts in sorted(attempts_counter.keys()):
        count = attempts_counter[attempts]
        bar = '█' * (count * 50 // num_games)
        print(f"  {attempts}회: {bar} {count} ({count/num_games*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description='숫자야구 AI 플레이')
    parser.add_argument('--model', type=str, default='models/best_model.pt',
                        help='모델 경로')
    parser.add_argument('--mode', type=str, default='demo',
                        choices=['demo', 'benchmark', 'interactive'],
                        help='실행 모드')
    parser.add_argument('--games', type=int, default=10,
                        help='플레이할 게임 수')
    args = parser.parse_args()
    
    # 환경 초기화
    env = NumberBaseballEnvForRL()
    
    if args.mode == 'interactive':
        interactive_play()
        return
    
    # 에이전트 초기화
    agent = SmartDQNAgent(
        state_size=env.state_size,
        action_size=env.action_size
    )
    
    # 모델 로드
    if os.path.exists(args.model):
        agent.load(args.model)
        agent.epsilon = 0  # 평가 모드
    else:
        print(f"[WARNING] 모델 파일을 찾을 수 없음: {args.model}")
        print("   학습되지 않은 에이전트로 시작합니다.")
    
    if args.mode == 'demo':
        for i in range(args.games):
            print(f"\n{'#'*60}")
            print(f"게임 {i+1}/{args.games}")
            play_game(agent, env, verbose=True)
    
    elif args.mode == 'benchmark':
        benchmark(agent, env, args.games)


if __name__ == "__main__":
    main()
