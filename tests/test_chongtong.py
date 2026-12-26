import unittest
from core.engine import MatgoEngine
from core.game_state import GameState
from core.card import FULL_DECK
from core.consts import CardType

class TestChongtong(unittest.TestCase):
    def setUp(self):
        self.engine = MatgoEngine()
        self.state = GameState()

    def _get_card(self, month, type_):
        for c in FULL_DECK:
            if c.month == month and c.type == type_:
                return c
        return None

    def test_floor_chongtong(self):
        """[규칙] 바닥 총통: 바닥에 같은 월 4장이면 선 승리"""
        # 강제로 바닥에 1월 4장 배치
        jan_cards = [c for c in FULL_DECK if c.month == 1]
        self.state.floor = jan_cards
        
        # 나머지 카드로 손패 채우기 (오류 방지)
        others = [c for c in FULL_DECK if c.month != 1]
        self.state.players[0].hand = others[:10]
        self.state.players[1].hand = others[10:20]
        self.state.deck = others[20:]
        
        # 선 설정
        self.state.turn = 0
        
        # 총통 체크 실행
        is_chongtong = self.engine.check_initial_chongtong(self.state)
        
        self.assertTrue(is_chongtong, "총통이 감지되어야 함")
        self.assertTrue(self.state.is_ended, "바닥 총통 시 게임 종료")
        self.assertEqual(self.state.winner, 0, "선(P0)이 승리해야 함")
        self.assertEqual(self.state.players[0].score, 10, "총통 점수는 10점")

    def test_hand_chongtong(self):
        """[규칙] 손패 총통: 손에 같은 월 4장이면 해당 플레이어 승리"""
        # P1에게 2월 4장 주기
        feb_cards = [c for c in FULL_DECK if c.month == 2]
        
        # 나머지 카드들 중, 각 월별로 4장이 뭉치지 않도록 분배해야 함.
        # 안전하게 하기 위해, 3월~12월의 카드들을 하나씩 돌아가며 분배
        others = [c for c in FULL_DECK if c.month != 2]
        
        # P1 나머지 6장
        p1_others = []
        # P0 10장
        p0_hand = []
        # Floor 8장
        floor = []
        
        # others에서 하나씩 뽑아서 분배 (총통 방지)
        # others는 정렬되어 있으므로 (1월, 3월, 4월...)
        # 그냥 순서대로 주면 1월 4장이 P0에게 갈 수 있음.
        # 따라서 섞거나, 하나씩 건너뛰며 줌.
        # 테스트의 결정론성을 위해 random.seed 고정 혹은 직접 인덱싱
        # 여기선 직접 인덱싱: 0,1,2,3 (1월) -> p1, p0, floor, deck
        
        # 간단하게: others를 섞지 않고, 4장씩 뭉쳐있는걸 찢어놓음
        # others: 1월(4), 3월(4), ... 12월(4) -> 44장
        
        # P1에게 줄 6장: 각기 다른 월
        p1_others = [self._get_card(m, CardType.PI) for m in range(3, 9)] # 3,4,5,6,7,8월 피 (6장)
        # 만약 피가 없으면 다른거. 안전하게 get_card 사용
        p1_others = []
        for m in range(3, 9):
            cards = [c for c in others if c.month == m]
            p1_others.append(cards[0])
            
        self.state.players[1].hand = feb_cards + p1_others
        
        # P0에게 줄 10장: 각기 다른 월 (최대 2장씩)
        p0_hand = []
        for m in range(1, 13):
            if m == 2: continue
            cards = [c for c in others if c.month == m and c not in p1_others]
            if cards: p0_hand.append(cards[0])
        # 부족하면 더 채움
        for c in others:
            if len(p0_hand) >= 10: break
            if c not in p1_others and c not in p0_hand:
                p0_hand.append(c)
                
        self.state.players[0].hand = p0_hand
        
        # 바닥 8장
        floor = []
        for c in others:
            if len(floor) == 8: break
            if c not in p1_others and c not in p0_hand:
                floor.append(c)
        self.state.floor = floor
        
        # 총통 체크 실행
        is_chongtong = self.engine.check_initial_chongtong(self.state)
        
        self.assertTrue(is_chongtong, "총통이 감지되어야 함")
        self.assertTrue(self.state.is_ended, "손패 총통 시 게임 종료")
        self.assertEqual(self.state.winner, 1, "4장을 가진 P1이 승리해야 함")
        self.assertEqual(self.state.players[1].score, 10, "총통 점수는 10점")

if __name__ == '__main__':
    unittest.main()
