import unittest

from server import analysis, elo

PGN = '''[TimeControl "600"]

1. e4 {[%clk 0:09:58]} e5 {[%clk 0:09:57]} 2. Nf3 {[%clk 0:09:50]} Nc6 {[%clk 0:09:40]}
3. Bc4 {[%clk 0:09:45]} Nd4 {[%clk 0:09:30]} 4. Nxe5 {[%clk 0:09:00]} Qg5 {[%clk 0:09:20]}
5. Nxf7 {[%clk 0:08:50]} Qxg2 {[%clk 0:09:10]} 6. Rf1 {[%clk 0:08:40]} Qxe4+ {[%clk 0:09:00]}
7. Be2 {[%clk 0:08:30]} Nf3# {[%clk 0:08:55]} 0-1'''


def analysed():
    """The game above with made-up evaluations: White blunders on move 4."""
    data = analysis.read_game(PGN)
    cps = [30, 30, 30, 30, 30, 30, 100, 100, -300, -300, -500, -500, -700, -700, -analysis.MATE_CP]
    for pos, cp in zip(data["positions"], cps):
        pos.update(eval={"cp": cp, "mate": None}, best_uci=None, wp_white=round(analysis.win_pct(cp), 1))
    losses = {7: 30.0, 9: 12.0, 11: 8.0}          # ply (1-based) -> win probability lost
    for i, mv in enumerate(data["moves"]):
        loss = losses.get(i + 1, 0.0)
        mv.update(loss=loss, best_uci=mv["uci"] if loss == 0 else None,
                  cls="blunder" if loss >= 20 else ("mistake" if loss >= 10 else ("inaccuracy" if loss else "best")))
    data["summary"] = {}
    return data


GAME = {"time_class": "rapid", "time_control": "600",
        "white": {"result": "checkmated"}, "black": {"result": "win"}}


class Features(unittest.TestCase):
    def setUp(self):
        self.f = elo.game_features(analysed(), GAME)

    def test_both_sides_share_the_same_feature_names(self):
        self.assertEqual(list(self.f["w"]), list(self.f["b"]))

    def test_error_rates(self):
        w, b = self.f["w"], self.f["b"]
        self.assertEqual(w["moves"], 7)
        self.assertAlmostEqual(w["blunder_rate"], 1 / 7)
        self.assertAlmostEqual(w["mistake_rate"], 1 / 7)
        self.assertAlmostEqual(w["inacc_rate"], 1 / 7)
        self.assertEqual(w["first_error"], 4)
        self.assertEqual(b["blunder_rate"], 0)
        self.assertAlmostEqual(b["acc"], 100, places=2)
        self.assertEqual(b["first_error"], 8)      # no error: one past the last move
        self.assertEqual(w["opp_acc"], b["acc"])

    def test_result_and_ending(self):
        self.assertEqual((self.f["w"]["score"], self.f["b"]["score"]), (0.0, 1.0))
        self.assertEqual(self.f["w"]["end_mate"], 1.0)
        self.assertEqual(self.f["b"]["end_mate"], 1.0)
        self.assertEqual(self.f["b"]["punish_rate"], 1.0)   # Black punished the blunder

    def test_opening_habits(self):
        self.assertEqual(self.f["b"]["queen_early"], 3)
        self.assertEqual(self.f["w"]["minors_out"], 2)      # g1 knight and f1 bishop
        self.assertEqual(self.f["w"]["castled"], 0.0)
        self.assertAlmostEqual(self.f["b"]["check_rate"], 2 / 7)

    def test_clock(self):
        w = self.f["w"]
        self.assertEqual(w["has_clock"], 1.0)
        self.assertAlmostEqual(w["clock_left"], 510 / 600)
        self.assertEqual(self.f["w"]["tc_rapid"], 1.0)

    def test_no_clock(self):
        data = analysed()
        for mv in data["moves"]:
            mv["spent"] = mv["clock"] = None
        w = elo.game_features(data, GAME)["w"]
        self.assertEqual(w["has_clock"], 0.0)
        self.assertTrue(all(w[k] == -1.0 for k in elo.CLOCK_KEYS))

    def test_engine_agreement(self):
        self.assertAlmostEqual(self.f["w"]["best_rate"], 4 / 7)
        self.assertEqual(self.f["b"]["best_rate"], 1.0)

    def test_pieces_moved(self):
        w = self.f["w"]
        self.assertAlmostEqual(w["share_knight"], 3 / 7)
        self.assertAlmostEqual(w["share_bishop"], 2 / 7)
        self.assertAlmostEqual(sum(w[f"share_{name}"] for _, name in elo.PIECES), 1.0)

    def test_position_and_ending(self):
        w, b = self.f["w"], self.f["b"]
        self.assertEqual(w["material_end"], 0)             # two pawns lost on each side
        self.assertEqual(w["material_total_end"], 74)
        self.assertEqual(w["material10"], 74)              # game ended before move 10: last position seen
        self.assertGreater(b["final_wp"], 99)
        self.assertEqual(b["resign_wp"], -1.0)             # nobody resigned
        self.assertEqual(w["clean_streak_abs"], 3)         # three clean moves before 4.Nxe5

    def test_opponent_copy(self):
        w, b = self.f["w"], self.f["b"]
        for name in ("best_rate", "acc_open", "spent_cv", "abs_cp20", "tension"):
            self.assertEqual(w["opp_" + name], b[name])
        self.assertNotIn("opp_score", w)                   # fixed by the player's own result
        self.assertEqual(w["plies"], b["plies"])

    def test_model_features_exist(self):
        model = elo.load_model()
        self.assertIsNotNone(model)
        self.assertFalse(set(model["features"]) - set(self.f["w"]))


class Model(unittest.TestCase):
    def test_tree_walk(self):
        part = {"init": 1000.0, "lr": 0.5,
                "trees": [{"f": [0, -1, -1], "t": [5.0, 0, 0], "l": [1, 0, 0], "r": [2, 0, 0], "v": [0, -100.0, 200.0]}]}
        self.assertEqual(elo._predict(part, [3.0]), 950.0)
        self.assertEqual(elo._predict(part, [9.0]), 1100.0)

    def test_short_games_are_not_judged(self):
        self.assertIsNone(elo.estimate(analysed(), GAME))    # 14 plies


if __name__ == "__main__":
    unittest.main()
