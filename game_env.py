"""
숫자야구 게임 환경 (OpenAI Gym 스타일)
"""
import random
from itertools import permutations
from typing import Tuple, List, Optional


class NumberBaseballEnv:
    """
    숫자야구 게임 환경
    
    규칙:
    - 4자리 숫자 (0-9, 중복 없음)
    - 스트라이크: 숫자와 위치 모두 맞음
    - 볼: 숫자는 맞지만 위치가 틀림
    """
    
    def __init__(self, num_digits: int = 4):
        self.num_digits = num_digits
        self.all_possible_numbers = self._generate_all_numbers()
        self.reset()
    
    def _generate_all_numbers(self) -> List[Tuple[int, ...]]:
        """가능한 모든 4자리 숫자 조합 생성 (중복 없음)"""
        digits = list(range(10))
        return list(permutations(digits, self.num_digits))
    
    def reset(self) -> dict:
        """게임 초기화"""
        self.secret = random.choice(self.all_possible_numbers)
        self.history = []  # (guess, strikes, balls) 기록
        self.candidates = list(self.all_possible_numbers)  # 가능한 정답 후보
        self.done = False
        self.attempts = 0
        self.max_attempts = 10
        
        return self._get_state()
    
    def _get_state(self) -> dict:
        """현재 상태 반환"""
        return {
            'history': self.history.copy(),
            'candidates_count': len(self.candidates),
            'attempts': self.attempts,
            'done': self.done
        }
    
    def _calculate_result(self, guess: Tuple[int, ...], secret: Tuple[int, ...]) -> Tuple[int, int]:
        """스트라이크와 볼 계산"""
        strikes = sum(g == s for g, s in zip(guess, secret))
        balls = len(set(guess) & set(secret)) - strikes
        return strikes, balls
    
    def _filter_candidates(self, guess: Tuple[int, ...], strikes: int, balls: int):
        """결과에 맞는 후보만 필터링"""
        self.candidates = [
            c for c in self.candidates
            if self._calculate_result(guess, c) == (strikes, balls)
        ]
    
    def step(self, guess: Tuple[int, ...]) -> Tuple[dict, float, bool, dict]:
        """
        한 턴 진행
        
        Args:
            guess: 추측한 4자리 숫자 튜플
            
        Returns:
            state: 현재 상태
            reward: 보상
            done: 게임 종료 여부
            info: 추가 정보
        """
        if self.done:
            return self._get_state(), 0, True, {'message': '게임이 이미 종료됨'}
        
        self.attempts += 1
        strikes, balls = self._calculate_result(guess, self.secret)
        self.history.append((guess, strikes, balls))
        self._filter_candidates(guess, strikes, balls)
        
        # 보상 계산
        if strikes == self.num_digits:
            # 정답! 빨리 맞출수록 높은 보상
            reward = 100 - (self.attempts - 1) * 10
            self.done = True
            info = {'message': f'정답! {self.attempts}번 만에 맞춤!', 'success': True}
        elif self.attempts >= self.max_attempts:
            # 실패
            reward = -50
            self.done = True
            info = {'message': f'실패! 정답: {self.secret}', 'success': False}
        else:
            # 진행 중 - 후보 줄인 정도에 따른 보상
            reduction_ratio = 1 - (len(self.candidates) / len(self.all_possible_numbers))
            reward = strikes * 5 + balls * 2 + reduction_ratio * 10
            info = {'strikes': strikes, 'balls': balls, 'candidates_left': len(self.candidates)}
        
        return self._get_state(), reward, self.done, info
    
    def get_valid_actions(self) -> List[Tuple[int, ...]]:
        """유효한 액션(후보 숫자들) 반환"""
        return self.candidates
    
    def get_action_index(self, action: Tuple[int, ...]) -> int:
        """액션을 인덱스로 변환"""
        return self.all_possible_numbers.index(action)
    
    def get_action_from_index(self, index: int) -> Tuple[int, ...]:
        """인덱스를 액션으로 변환"""
        return self.all_possible_numbers[index]
    
    def render(self):
        """게임 상태 출력"""
        print(f"\n{'='*40}")
        print(f"시도 횟수: {self.attempts}/{self.max_attempts}")
        print(f"남은 후보 수: {len(self.candidates)}")
        print(f"{'='*40}")
        
        if self.history:
            print("추측 기록:")
            for i, (guess, s, b) in enumerate(self.history, 1):
                guess_str = ''.join(map(str, guess))
                print(f"  {i}. {guess_str} → {s}S {b}B")
        
        if self.done:
            print(f"\n정답: {''.join(map(str, self.secret))}")


class NumberBaseballEnvForRL(NumberBaseballEnv):
    """
    강화학습에 최적화된 환경
    상태를 텐서로 표현
    """
    
    def __init__(self, num_digits: int = 4):
        super().__init__(num_digits)
        self.state_size = self._calculate_state_size()
        self.action_size = len(self.all_possible_numbers)
    
    def _calculate_state_size(self) -> int:
        """상태 벡터 크기 계산"""
        # 각 시도: 4자리 숫자 (40 = 4 * 10 one-hot) + strikes (5) + balls (5)
        # 최대 10번 시도
        history_size = self.max_attempts * (self.num_digits * 10 + 5 + 5)
        # 현재 시도 횟수 (11)
        attempt_size = self.max_attempts + 1
        # 후보 수 정보 (정규화된 값 1개)
        candidate_size = 1
        
        return history_size + attempt_size + candidate_size
    
    def get_state_tensor(self) -> List[float]:
        """상태를 텐서로 변환"""
        import numpy as np
        
        state = []
        
        # 1. 히스토리 인코딩
        for i in range(self.max_attempts):
            if i < len(self.history):
                guess, strikes, balls = self.history[i]
                # 숫자 원-핫 인코딩
                for digit in guess:
                    one_hot = [0] * 10
                    one_hot[digit] = 1
                    state.extend(one_hot)
                # 스트라이크 원-핫
                strike_hot = [0] * 5
                strike_hot[strikes] = 1
                state.extend(strike_hot)
                # 볼 원-핫
                ball_hot = [0] * 5
                ball_hot[balls] = 1
                state.extend(ball_hot)
            else:
                # 빈 시도
                state.extend([0] * (self.num_digits * 10 + 5 + 5))
        
        # 2. 현재 시도 횟수
        attempt_hot = [0] * (self.max_attempts + 1)
        attempt_hot[self.attempts] = 1
        state.extend(attempt_hot)
        
        # 3. 후보 수 비율
        candidate_ratio = len(self.candidates) / len(self.all_possible_numbers)
        state.append(candidate_ratio)
        
        return state
    
    def get_valid_action_mask(self) -> List[int]:
        """유효한 액션 마스크 반환"""
        mask = [0] * self.action_size
        for candidate in self.candidates:
            idx = self.get_action_index(candidate)
            mask[idx] = 1
        return mask


if __name__ == "__main__":
    # 테스트
    env = NumberBaseballEnvForRL()
    state = env.reset()
    
    print(f"총 가능한 숫자 조합: {len(env.all_possible_numbers)}")
    print(f"상태 벡터 크기: {env.state_size}")
    print(f"액션 공간 크기: {env.action_size}")
    
    # 랜덤 플레이 테스트
    print("\n=== 랜덤 플레이 테스트 ===")
    done = False
    while not done:
        valid_actions = env.get_valid_actions()
        action = random.choice(valid_actions)
        state, reward, done, info = env.step(action)
        env.render()
        print(f"보상: {reward:.2f}")
