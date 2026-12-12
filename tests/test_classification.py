"""Run with:  .venv/bin/python -m unittest discover tests"""
import unittest

import chess

from server import analysis, chesscom, commentary


def board_after(*sans: str) -> chess.Board:
    b = chess.Board()
    for san in sans:
        b.push_san(san)
    return b


class WinProbability(unittest.TestCase):
    def test_symmetry_and_bounds(self):
        self.assertAlmostEqual(analysis.win_pct(0), 50.0)
        self.assertAlmostEqual(analysis.win_pct(300) + analysis.win_pct(-300), 100.0)
        self.assertGreater(analysis.win_pct(analysis.MATE_CP), 99)
        self.assertLess(analysis.win_pct(-analysis.MATE_CP), 1)

    def test_accuracy(self):
        self.assertAlmostEqual(analysis.move_accuracy(0), 100.0, places=1)
        self.assertLess(analysis.move_accuracy(30), 30)


class Classification(unittest.TestCase):
    def cls(self, loss, **kw):
        args = dict(loss=loss, is_best=False, forced=False, prev_opp_loss=0, wp_before=50, wp_after=50 - loss)
        args.update(kw)
        return analysis.classify(**args)

    def test_thresholds(self):
        self.assertEqual(self.cls(0, is_best=True), "best")
        self.assertEqual(self.cls(1.9), "excellent")
        self.assertEqual(self.cls(4.9), "good")
        self.assertEqual(self.cls(9.9), "inaccuracy")
        self.assertEqual(self.cls(19.9), "mistake")
        self.assertEqual(self.cls(20), "blunder")

    def test_forced_wins_over_everything(self):
        self.assertEqual(self.cls(40, forced=True), "forced")

    def test_miss_is_an_unpunished_gift(self):
        # opponent blundered (+36), we drifted back to equal: a miss
        self.assertEqual(self.cls(36, prev_opp_loss=36, wp_before=86, wp_after=50), "miss")
        # same loss but we end up clearly worse: a blunder
        self.assertEqual(self.cls(60, prev_opp_loss=36, wp_before=86, wp_after=26), "blunder")
        # no gift from the opponent: a blunder
        self.assertEqual(self.cls(36, prev_opp_loss=2, wp_before=86, wp_after=50), "blunder")


class Sacrifice(unittest.TestCase):
    def test_exchange_evaluation(self):
        # pawn takes a knight defended by a pawn: +3, then the pawn is lost: net +2
        b = chess.Board("4k3/8/3p4/4n3/3P4/8/8/4K3 w - - 0 1")
        self.assertEqual(analysis.see_capture(b, b.parse_san("dxe5")), 2)
        # queen takes a defended pawn: +1 -9
        b = chess.Board("4k3/8/3p4/4p3/8/8/8/4QK2 w - - 0 1")
        self.assertEqual(analysis.see_capture(b, b.parse_san("Qxe5+")), 1 - 9)

    def test_bishop_for_pawn_is_a_sacrifice(self):
        b = chess.Board("r1bq1rk1/pppn1ppp/4pn2/3p4/3P4/2NBPN2/PPP2PPP/R1BQK2R w KQ - 0 1")
        self.assertTrue(analysis.is_sacrifice(b, b.parse_san("Bxh7+")))

    def test_piece_left_en_prise_is_a_sacrifice(self):
        b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")
        self.assertFalse(analysis.is_sacrifice(b, b.parse_san("Ng5")))    # nothing can be taken
        self.assertTrue(analysis.is_sacrifice(b, b.parse_san("Nxe5")))    # knight for a pawn
        self.assertTrue(analysis.is_sacrifice(b, b.parse_san("Bxf7+")))   # bishop for a pawn

    def test_even_trade_is_not_a_sacrifice(self):
        b = chess.Board("8/8/4k3/3q4/8/8/8/3QK3 w - - 0 1")
        self.assertFalse(analysis.is_sacrifice(b, b.parse_san("Qxd5+")))

    def test_pawn_sacrifice_does_not_count(self):
        b = board_after("e4", "e5")
        self.assertFalse(analysis.is_sacrifice(b, b.parse_san("f4")))

    def test_least_bad_way_out_of_a_fork_is_not_a_sacrifice(self):
        # queen and bishop both attacked: every move loses a piece
        b = board_after("e4", "d5", "exd5", "Qxd5", "Nc3", "Qd8", "Bc4", "e5", "Nf3", "Nc6", "O-O", "Bc5", "Ng5", "Qxg5", "d4")
        self.assertFalse(analysis.is_sacrifice(b, b.parse_san("Qh4")))

    def test_promoted_piece_taken_is_not_a_sacrifice(self):
        b = chess.Board("1r4k1/P7/8/8/8/8/8/4K3 w - - 0 1")
        self.assertFalse(analysis.is_sacrifice(b, b.parse_san("a8=Q")))


class Parsing(unittest.TestCase):
    def test_time_control(self):
        self.assertEqual(analysis.parse_time_control("600"), (600.0, 0.0))
        self.assertEqual(analysis.parse_time_control("120+1"), (120.0, 1.0))
        self.assertEqual(analysis.parse_time_control("1/86400"), (None, 0.0))

    def test_read_game_clocks(self):
        pgn = '[TimeControl "120+1"]\n\n1. e4 {[%clk 0:01:59.5]} 1... e5 {[%clk 0:02:00]} 2. Nf3 {[%clk 0:01:55]} *'
        g = analysis.read_game(pgn)
        self.assertEqual([m["san"] for m in g["moves"]], ["e4", "e5", "Nf3"])
        self.assertEqual(len(g["positions"]), 4)
        self.assertEqual(g["moves"][0]["spent"], 1.5)   # 120 - 119.5 + 1
        self.assertEqual(g["moves"][2]["spent"], 5.5)   # 119.5 - 115 + 1

    def test_opening_name(self):
        url = "https://www.chess.com/openings/Scandinavian-Defense-Mieses-Kotrc-Variation-3.Nc3-Qd8-4.Bc4"
        self.assertEqual(chesscom._opening_name(url), "Scandinavian Defense Mieses Kotrc Variation")
        self.assertIsNone(chesscom._opening_name(None))

    def test_username_validation(self):
        with self.assertRaises(chesscom.ChessComError):
            chesscom.fetch_recent("../../etc/passwd")


class CoachDigest(unittest.TestCase):
    def analysed(self):
        data = analysis.read_game('[TimeControl "600"]\n\n1. e4 e5 2. Qh5 Ke7 3. Qxe5# 1-0')
        evals = [30, 20, 10, 10, 900, analysis.MATE_CP]   # one per position, White's view
        for pos, cp in zip(data["positions"], evals):
            pos.update(eval={"cp": cp, "mate": 1 if cp == analysis.MATE_CP else None}, pv=["Nf3", "Nc6"], best_uci="g1f3")
        data["positions"][-1]["eval"]["mate"] = 0
        for mv, cls, loss in zip(data["moves"], ["best", "best", "good", "blunder", "best"], [0, 0, 3, 45, 0]):
            mv.update(cls=cls, loss=loss, best_san="Nf3", best_uci="g1f3")
        data["summary"] = {"w": {"accuracy": 95.0}, "b": {"accuracy": 60.0}}
        data["engine"] = {"name": "Stockfish", "nodes": 1}
        return data

    def game(self):
        return {"user_color": "b", "outcome": "loss", "time_class": "rapid", "time_control": "600", "opening": "Kings Pawn",
                "white": {"username": "SomeOpponent", "rating": 900, "result": "win"},
                "black": {"username": "SomeUser", "rating": 850, "result": "checkmated"}}

    def test_line_numbering(self):
        self.assertEqual(commentary._line(["Qe2", "Bd4", "Ne4"], 12, 7), "7. Qe2 Bd4 8. Ne4")
        self.assertEqual(commentary._line(["Qxg5", "d4", "Qh4"], 13, 7), "7... Qxg5 8. d4 Qh4")

    def test_candidates_are_the_big_swings(self):
        self.assertEqual(commentary.pick_candidates(self.analysed()), [3])

    def test_digest_content(self):
        digest = commentary.build_digest(self.game(), self.analysed())
        self.assertIn("You played Black, rated 850 (beginner)", digest)
        self.assertIn("Result: you lost (checkmated).", digest)
        self.assertIn("4 | 2... Ke7 | you | blunder | +9.0 | 45 |", digest)
        self.assertIn("5 | 3. Qxe5# | opp | best | # | 0 |", digest)
        self.assertIn("ply 4: 2... Ke7 by you, blunder. Eval +0.1 -> +9.0.", digest)
        self.assertIn("Engine's best line instead: 2... Nf3 3. Nc6", digest)
        # usernames are not needed by the model and are left out
        self.assertNotIn("SomeUser", digest)
        self.assertNotIn("SomeOpponent", digest)

    def test_unknown_settings_are_refused(self):
        with self.assertRaises(commentary.CoachError):
            commentary.review(self.game(), self.analysed(), {"provider": "api", "model": "other", "effort": "low"})


if __name__ == "__main__":
    unittest.main()
