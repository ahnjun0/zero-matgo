import unittest
from core.card import FULL_DECK
from core.consts import CardType, CardCode
from core.rules import MatgoRules
from core.game_state import GameState, PlayerState, GamePhase
from core.engine import MatgoEngine

class TestMatgoRulesComprehensive(unittest.TestCase):
    def setUp(self):
        self.engine = MatgoEngine()
        self.rules = MatgoRules()
        self.full_deck = FULL_DECK[:]

    def _get_card(self, month, type_):
        """Helper to find a specific card from the deck"""
        for c in self.full_deck:
            if c.month == month and c.type == type_:
                return c
        return None

    def _get_cards_by_indices(self, indices):
        """Helper to get cards by ID"""
        return [c for c in self.full_deck if c.id in indices]

    # =================================================================
    # 1. 점수 계산 규칙 (Scoring Rules)
    # =================================================================
    def test_kwang_scoring(self):
        """[규칙] 광 점수 계산: 3광(3점), 비광포함3광(2점), 4광(4점), 5광(15점)"""
        # 1. 3광 (비광 제외)
        cards = [
            self._get_card(1, CardType.KWANG), # 1광
            self._get_card(3, CardType.KWANG), # 3광
            self._get_card(8, CardType.KWANG)  # 8광
        ]
        res = self.rules.calculate_score(cards)
        self.assertEqual(res.score, 3, "3광(비광X)은 3점이어야 함")

        # 2. 비광 포함 3광
        cards = [
            self._get_card(1, CardType.KWANG),
            self._get_card(3, CardType.KWANG),
            self._get_card(12, CardType.KWANG) # 비광
        ]
        res = self.rules.calculate_score(cards)
        self.assertEqual(res.score, 2, "비광 포함 3광은 2점이어야 함")

        # 3. 5광
        cards = [c for c in self.full_deck if c.type == CardType.KWANG]
        res = self.rules.calculate_score(cards)
        self.assertEqual(res.score, 15, "5광은 15점이어야 함")

    def test_godori_scoring(self):
        """[규칙] 고도리: 2월, 4월, 8월 열끗 모으면 5점"""
        cards = [
            self._get_card(2, CardType.YUL),
            self._get_card(4, CardType.YUL),
            self._get_card(8, CardType.YUL)
        ]
        res = self.rules.calculate_score(cards)
        self.assertEqual(res.score, 5, "고도리는 5점이어야 함")

    def test_pi_scoring(self):
        """[규칙] 피 점수: 10장=1점, 이후 1장당 1점 추가. 쌍피는 2장 취급"""
        # 일반 피 10장
        cards = [c for c in self.full_deck if c.type == CardType.PI and c.code == CardCode.NORMAL][:10]
        res = self.rules.calculate_score(cards)
        self.assertEqual(res.score, 1, "피 10장은 1점이어야 함")

        # 일반 피 9장 + 쌍피 1장 = 11장 취급 -> 2점
        cards = [c for c in self.full_deck if c.type == CardType.PI and c.code == CardCode.NORMAL][:9]
        # 쌍피 찾기 (11월, 12월 등)
        ssang_pis = [c for c in self.full_deck if c.code == CardCode.SSANG_PI]
        cards.append(ssang_pis[0])
        
        res = self.rules.calculate_score(cards)
        self.assertEqual(res.pi_cnt, 11, "피 9장 + 쌍피 1장은 11피여야 함")
        self.assertEqual(res.score, 2, "11피는 2점이어야 함")

    # =================================================================
    # 2. 국진(9월 열끗) 이동 규칙 (Gukjin Mechanics)
    # =================================================================
    def test_gukjin_update_logic(self):
        """[규칙] 국진 이동: 7점 미만일 때만 쌍피로 이동하여 점수를 냄"""
        player = PlayerState()
        
        # 상황 1: 열끗으로 6점, 쌍피로 7점 -> 이동해야 함
        # 국진
        gukjin = self._get_card(9, CardType.YUL)
        player.collected = [gukjin]
        
        # 피 10장 (1점) -> 국진 합치면 12장 (3점)
        # 점수 조작을 위해 피를 더 추가
        # 열끗 점수 0점 (국진 1장)
        # 피 점수: 10장=1점. 
        # 목표: 열끗 < 7, 피 >= 7
        
        # 피 14장 (5점) + 국진(2피) = 16장 (7점)
        pis = [c for c in self.full_deck if c.type == CardType.PI and c.code == CardCode.NORMAL][:14]
        player.collected.extend(pis)
        
        # 현재: 열끗 1장(0점), 피 14장(5점)
        # 이동 시: 피 16장(7점) -> 이동해야 함!
        self.engine._update_score(player)
        self.assertTrue(player.gukjin_is_pi, "쌍피로 이동 시 7점 이상이면 이동해야 함")
        self.assertEqual(player.score, 7)

    def test_gukjin_stop_optimization(self):
        """[규칙] STOP 시 국진 이동: 점수가 더 높으면 무조건 이동"""
        state = GameState()
        p0 = state.players[0]
        p1 = state.players[1]
        state.turn = 0
        
        # 국진 + 피 많이 (이동하면 점수 폭발)
        gukjin = self._get_card(9, CardType.YUL)
        pis = [c for c in self.full_deck if c.type == CardType.PI and c.code == CardCode.NORMAL][:14] # 5점
        p0.collected = [gukjin] + pis
        p0.score = 5 # 현재 점수 (아직 이동 안 함)
        p0.gukjin_is_pi = False
        
        # STOP 선언 (Action 51)
        # _handle_go_stop 내부 로직 테스트
        # 이동 전: 5점 (피 14)
        # 이동 후: 7점 (피 16) -> 이동해야 함
        
        score, ended, info = self.engine._handle_go_stop(state, 51)
        
        self.assertTrue(p0.gukjin_is_pi, "STOP 시 점수가 더 높으면 국진 이동해야 함")
        self.assertTrue(score >= 7, "최종 점수는 7점 이상이어야 함")

    def test_gukjin_defense_pibak(self):
        """[규칙] 패배 시 국진 이동: 피박을 면할 수 있을 때만 이동"""
        # 승자: 피 12장 (3점) -> 피박 조건 성립 (10장 이상)
        winner = PlayerState()
        winner.collected = [c for c in self.full_deck if c.type == CardType.PI and c.code == CardCode.NORMAL][:12]
        
        # 패자: 국진 + 피 6장
        # 열끗 유지 시: 피 6장 -> 피박 (7장 이하)
        # 쌍피 이동 시: 피 8장 -> 피박 면함 (8장 > 7장)
        loser = PlayerState()
        gukjin = self._get_card(9, CardType.YUL)
        pis = [c for c in self.full_deck if c.type == CardType.PI and c.code == CardCode.NORMAL][:6]
        loser.collected = [gukjin] + pis
        loser.gukjin_is_pi = False
        
        # 점수 계산 호출
        final_score = self.engine._calculate_final_score(winner, loser)
        
        # 피박이 적용되지 않아야 함 (승자 점수 3점 * 1배 = 3점)
        # 만약 피박이면 6점
        self.assertEqual(final_score, 3, "국진을 이동하여 피박을 면했으므로 점수는 2배가 아니어야 함")

    # =================================================================
    # 3. 특수 규칙 (Special Mechanics)
    # =================================================================
    def test_bomb_steals_pi(self):
        """[규칙] 폭탄: 폭탄 사용 시 상대 피 1장을 뺏어오고 흔들기 횟수 증가"""
        state = GameState()
        p0 = state.players[0]
        p1 = state.players[1]
        state.turn = 0
        
        # P0 손패: 1월 3장 (폭탄 준비)
        p0.hand = [
            self._get_card(1, CardType.KWANG),
            self._get_card(1, CardType.TTI),
            self._get_card(1, CardType.PI)
        ]
        target_card = p0.hand[0]
        
        # 바닥: 1월 1장
        # 1월 피가 위에서 이미 쓰였을 수 있으니 안전하게 찾기
        used_ids = [c.id for c in p0.hand]
        floor_card = next(c for c in self.full_deck if c.month == 1 and c.id not in used_ids)
        state.floor = [floor_card]
        
        # P1: 피 1장 보유 (뺏길 예정)
        steal_target = next(c for c in self.full_deck if c.type == CardType.PI and c.month != 1)
        p1.collected = [steal_target]
        
        # Action: 폭탄 카드 내기
        self.engine.process_action(state, target_card.id)
        
        # 검증
        self.assertEqual(p0.bomb_count, 1, "폭탄 카운트 증가해야 함")
        self.assertEqual(p0.shake_count, 1, "흔들기 카운트 증가해야 함")
        # collected 개수는 덱에서 뒤집은 카드에 따라 달라질 수 있으므로, 상대 피가 줄었는지만 확인
        self.assertEqual(len(p1.collected), 0, "상대 피를 뺏어와야 함")
        
        # Dummy Card 지급 확인
        dummy_cnt = sum(1 for c in p0.hand if c.type == CardType.DUMMY)
        self.assertEqual(dummy_cnt, 2, "폭탄 시 더미 카드 2장 지급")

    def test_nagari_rules(self):
        """[규칙] 나가리: 고를 했으나 추가 점수가 없거나, 패가 다 떨어질 때까지 스톱을 안 함"""
        # 1. Exhaustion Nagari
        state = GameState()
        state.players[0].hand = []
        state.players[1].hand = []
        state.turn = 0
        
        # 임의로 mechanics 호출 (패가 없는 상태)
        reward, done, info = self.engine._resolve_mechanics(state, None, None)
        
        self.assertTrue(done)
        self.assertIsNone(state.winner, "승자가 없어야 함 (나가리)")
        self.assertIn("Nagari", info.get("info", ""), "나가리 메시지 확인")

    def test_bak_penalties(self):
        """[규칙] 박: 광박, 피박, 멍박 계산"""
        # 1. 광박 (승자 3광, 패자 0광)
        winner = PlayerState()
        winner.collected = [
            self._get_card(1, CardType.KWANG),
            self._get_card(3, CardType.KWANG),
            self._get_card(8, CardType.KWANG)
        ] # 3점
        
        loser = PlayerState()
        loser.collected = [] # 0광
        
        score = self.engine._calculate_final_score(winner, loser)
        # 3점 * 2(광박) = 6점
        self.assertEqual(score, 6, "광박 적용 시 2배여야 함")
        
        # 2. 멍박 (승자 7열, 패자 무관)
        # 주의: 단순히 YUL 타입 7장을 가져오면 고도리(5점)가 포함될 수 있음.
        # 고도리가 포함되면 1점(7장) + 5점(고도리) = 6점 -> 멍박(2배) = 12점이 됨.
        # 테스트의 의도는 멍박 배율 확인이므로, 고도리가 포함되지 않도록 하거나 점수를 맞춰야 함.
        
        # 고도리 제외하고 7장 뽑기
        yuls = [c for c in self.full_deck if c.type == CardType.YUL and c.code != CardCode.GODORI]
        # 만약 고도리 제외하고 7장이 안되면(열끗은 총 9장, 고도리 3장 빼면 6장임), 고도리를 섞되 3장이 안되게 함
        yuls = [c for c in self.full_deck if c.type == CardType.YUL]
        # 고도리 3장이 다 들어가지 않도록 조정 (앞에서부터 자르면 2,4,8월이 다 들어갈 수 있음)
        # 2월(4), 4월(12), 8월(28) -> 인덱스 확인 필요하지만, 안전하게 구성
        
        # 직접 구성: 고도리 아닌 열끗 6장 + 고도리 1장
        non_godori_yuls = [c for c in self.full_deck if c.type == CardType.YUL and c.code != CardCode.GODORI]
        godori_yuls = [c for c in self.full_deck if c.type == CardType.YUL and c.code == CardCode.GODORI]
        
        winner.collected = non_godori_yuls[:] # 6장
        winner.collected.append(godori_yuls[0]) # 1장 추가 -> 총 7장
        
        # 점수: 7장(1점). 고도리는 1장뿐이라 점수 없음.
        loser.collected = []
        
        score = self.engine._calculate_final_score(winner, loser)
        # 1점 * 2(멍박) = 2점
        self.assertEqual(score, 2, "멍박 적용 시 2배여야 함")

    def test_ppeok_mechanics(self):
        """[규칙] 뻑(Ppeok) 및 자뻑(Self-Ppeok) 테스트"""
        state = GameState()
        p0 = state.players[0]
        p1 = state.players[1]
        state.turn = 0
        
        # 1월 카드 4장 확보 및 분배
        jan_cards = [c for c in self.full_deck if c.month == 1]
        self.assertEqual(len(jan_cards), 4, "1월 카드는 4장이어야 함")
        
        floor_card = jan_cards[0]
        hand_card = jan_cards[1]
        deck_card = jan_cards[2]
        last_card = jan_cards[3] # 자뻑용 마지막 카드
        
        # 1. 뻑 발생 (Ppeok Generation)
        # 상황: 바닥에 1월 1장, 손에서 1월 냄, 덱에서 1월 나옴 -> 3장 쌓임 (뻑)
        
        # 바닥: 1월 1장
        state.floor = [floor_card]
        
        # 손패: 1월 1장
        p0.hand = [hand_card]
        
        # 덱: 1월 1장 (맨 위)
        state.deck = [deck_card]
        
        # Action
        self.engine.process_action(state, hand_card.id)
        
        # 검증
        self.assertEqual(len(state.floor), 3, "뻑 발생 시 바닥에 3장이 쌓여야 함")
        self.assertEqual(len(p0.collected), 0, "뻑 발생 시 아무것도 못 먹음")
        self.assertEqual(state.ppeok_owners[1], 0, "1월 뻑의 주인은 P0이어야 함")
        
        # 2. 뻑 먹기 (Eating Ppeok) - 자뻑 (Self-Ppeok)
        # 상황: 다음 턴에 P0이 다시 1월을 내서(혹은 뒤집어서) 먹음
        # 여기선 턴을 강제로 P0으로 유지하여 자뻑 테스트
        state.turn = 0
        # 앞 단계에서 패 소진(나가리)으로 게임이 끝났으므로, 같은 상태를 이어 쓰기 위해 되살린다.
        state.is_ended = False
        state.phase = GamePhase.PLAY_CARD
        
        # 손패: 1월 나머지 1장
        p0.hand = [last_card]
        
        # 덱: 상관없는 카드
        state.deck = [self._get_card(2, CardType.PI)]
        
        # 상대방 피 준비 (뺏어오기 위해)
        p1.collected = [
            self._get_card(3, CardType.PI),
            self._get_card(4, CardType.PI),
            self._get_card(5, CardType.PI)
        ]
        
        # Action
        self.engine.process_action(state, last_card.id)
        
        # 검증
        # 뻑을 먹으면 바닥의 3장은 사라지고, 덱에서 나온 2월 카드가 바닥에 남아야 함 -> 1장
        self.assertEqual(len(state.floor), 1, "뻑을 먹으면 바닥이 비어야 함 (덱 카드 1장 남음)")
        # 먹은 패: 바닥3 + 낸거1 + 덱1(쪽 아님) + 바닥매칭(없음) -> 4장 + 덱1장
        # 정확히는 1월 4장을 다 먹었는지 확인
        collected_jan = [c for c in p0.collected if c.month == 1]
        self.assertEqual(len(collected_jan), 4, "1월 패 4장을 모두 먹어야 함")
        
        # 자뻑 피 뺏기 (2장)
        # P1의 피가 3장 -> 1장 남아야 함
        self.assertEqual(len(p1.collected), 1, "자뻑 시 상대 피 2장을 뺏어야 함")
        self.assertEqual(state.ppeok_owners[1], -1, "먹은 후엔 뻑 소유권 삭제 (값 -1)")

    def test_three_ppeok(self):
        """[규칙] 쓰리뻑: 한 게임에서 뻑을 3번 내면 7점으로 즉시 승리"""
        state = GameState()
        p0 = state.players[0]
        p1 = state.players[1]
        state.turn = 0
        
        # 상대방 손패에 카드를 넉넉히 줘서 게임이 조기 종료되지 않도록 함
        p1.hand = [self._get_card(12, CardType.PI)] * 10
        
        # 1. 첫 번째 뻑
        p0.ppeok_count = 0
        
        # 강제로 뻑 상황 연출 (process_action 대신 내부 로직 테스트가 어려우므로, 
        # process_action을 호출하되 덱/바닥 조작)
        
        # 1월 뻑
        state.floor = [self._get_card(1, CardType.PI)]
        p0.hand = [self._get_card(1, CardType.KWANG)]
        state.deck = [self._get_card(1, CardType.TTI)]
        
        self.engine.process_action(state, p0.hand[0].id)
        self.assertEqual(p0.ppeok_count, 1, "첫 번째 뻑 카운트")
        self.assertFalse(state.is_ended, "아직 게임 안 끝남")
        
        # 2. 두 번째 뻑 (턴 유지 가정)
        state.turn = 0
        state.floor = [self._get_card(2, CardType.PI)]
        p0.hand = [self._get_card(2, CardType.YUL)]
        state.deck = [self._get_card(2, CardType.TTI)]
        
        self.engine.process_action(state, p0.hand[0].id)
        self.assertEqual(p0.ppeok_count, 2, "두 번째 뻑 카운트")
        self.assertFalse(state.is_ended)
        
        # 3. 세 번째 뻑 -> 승리
        state.turn = 0
        state.floor = [self._get_card(3, CardType.PI)]
        p0.hand = [self._get_card(3, CardType.KWANG)]
        state.deck = [self._get_card(3, CardType.TTI)]
        
        reward, done, info = self.engine.process_action(state, p0.hand[0].id)
        
        self.assertEqual(p0.ppeok_count, 3, "세 번째 뻑 카운트")
        self.assertTrue(done, "게임 종료되어야 함")
        self.assertEqual(state.winner, 0, "P0 승리")
        self.assertEqual(p0.score, 7, "쓰리뻑은 7점")
        self.assertIn("Three Ppeok", info.get("info", ""), "쓰리뻑 메시지 확인")

if __name__ == '__main__':
    unittest.main()
