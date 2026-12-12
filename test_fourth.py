"""Regression tests for the fourth scorer and its archive-free diagnostics."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from benchmark import bootstrap
from clock_audit import labels
from fourth import analyze, ledger, overlap, refined_prediction, split, table
from kast import counts, eligible, round_flags, summary
from openrating import RIO_IDS, load_model
from second import prediction
from test_openrating import example


def kill(tick, killer, victim, **extras):
    return dict(
        tick=tick,
        killer=killer,
        victim=victim,
        kit=False,
        assist="",
        flash="",
        damage={killer: 100},
        **extras,
    )


class TradeClock(unittest.TestCase):
    def test_tick_boundaries(self):
        for elapsed in range(319, 386):
            phases = eligible(120, 120 + elapsed)
            self.assertEqual(phases.sum(), min(64, max(0, 384 - elapsed)))
            self.assertEqual(overlap(120, 120 + elapsed), phases.mean())

    def test_at_most_one_traded_death_per_return(self):
        r = example()
        r["events"] = [kill(64, "a", "f"), kill(128, "a", "g"), kill(416, "h", "a")]
        flags = round_flags(r)
        self.assertEqual(flags["f"].sum(), 32)
        np.testing.assert_array_equal(flags["f"], ~flags["g"])
        self.assertTrue(flags["a"].all())

    def test_shared_clock_across_rounds(self):
        # Both 5.5 second windows are individually ambiguous. Offsetting the
        # second by half a second gives exactly one trade for every phase.
        rounds = [
            dict(
                example(),
                plant=None,
                events=[kill(t, "a", "f"), kill(t + 352, "g", "a")],
            )
            for t in (64, 96)
        ]
        self.assertEqual(
            summary(counts(rounds[:1])["f"], 1),
            {"kast": 100, "min_kast": 0, "max_kast": 100},
        )
        np.testing.assert_array_equal(counts(rounds)["f"], 1)
        scores = analyze("mirage", rounds, load_model())["f"]["all"]
        for key in ["kast", "min_kast", "max_kast"]:
            self.assertEqual(scores[key], 50)

    def test_assist_types_and_single_round_credit(self):
        r = example()
        r["events"] = [
            dict(kill(10, "a", "f"), assist="b", flash="c"),
            kill(11, "a", "g"),
            kill(20, "h", "b"),
            kill(21, "h", "c"),
            kill(22, "", "d", world=True),
            kill(23, "", "e", friendly="e"),
        ]
        for p, values in counts([r]).items():
            np.testing.assert_array_equal(values, int(p in "abdhij"), err_msg=p)


class SwingTransfers(unittest.TestCase):
    def test_failed_trade_moves_cost_between_victims(self):
        cfg = load_model()
        for elapsed, weight in [(320, 1), (352, 0.5), (384, 0)]:
            with self.subTest(elapsed=elapsed):
                r = dict(
                    example(),
                    plant=None,
                    events=[kill(10, "a", "f"), kill(10 + elapsed, "a", "g")],
                )

                def predict(s):
                    return {5: 0.45, 4: 0.65, 3: 0.75}[s[2]]

                base = ledger("mirage", r, predict, cfg, fail=(0, 0))
                net = ledger("mirage", r, predict, cfg)
                adjustment = weight * (0.24 * 0.20 + 0.08 * 0.10)
                for p in set(base) | set(net):
                    expected = {"f": adjustment, "g": -adjustment}.get(p, 0)
                    self.assertAlmostEqual(net[p] - base[p], expected)

    def test_return_kill_shares(self):
        recent = [(kill(1, "a", "f"), 0.2, 1.0), (kill(2, "a", "g"), 0.1, 1.0)]
        e = dict(kill(3, "h", "a"), damage={"i": 50, "h": 50}, flash="j")
        shares = split(e, recent)
        for p, w in {"f": 0.2, "g": 0.2, "h": 0.32, "i": 0.18, "j": 0.1}.items():
            self.assertAlmostEqual(shares[p], w)
        self.assertAlmostEqual(sum(shares.values()), 1)

    def test_trace_balances_and_excludes_exit_kills(self):
        cfg = load_model()
        predict = prediction(cfg)
        r = example()
        trace = []
        net = ledger("mirage", r, predict, cfg, trace)
        self.assertEqual([x[0] for x in trace], [120, 240, 3000])
        for *_, changes in trace:
            self.assertAlmostEqual(sum(changes.values()), 0)
        for p, v in net.items():
            self.assertAlmostEqual(100 * v, sum(e[-1].get(p, 0) for e in trace))
        r["events"].append(kill(3001, "a", "g"))
        self.assertEqual(ledger("mirage", r, predict, cfg), net)
        self.assertFalse(round_flags(r)["g"].any())


class PublishedResults(unittest.TestCase):
    def test_clock_audit(self):
        truth = labels().xs("all", level="side").sort_index()
        audit = (
            pd.read_csv("kast_audit.csv")
            .set_index(["match", "map", "player"])
            .sort_index()
        )
        pd.testing.assert_index_equal(audit.index, truth.index)
        np.testing.assert_allclose(audit.published, truth.kast)
        np.testing.assert_array_equal(audit.rounds, truth.rounds)
        rounds = (
            audit[["published", "estimated", "low", "high"]]
            .mul(audit.rounds / 100, axis=0)
            .round()
        )
        self.assertTrue(rounds.published.between(rounds.low, rounds.high).all())
        diff = (rounds.published - rounds.estimated).abs()
        self.assertEqual(diff.value_counts().to_dict(), {0: 2420, 1: 70})
        clocks = (
            pd.read_csv("clock_counts.csv").set_index(["match", "map"]).sort_index()
        )
        pd.testing.assert_index_equal(
            clocks.index, truth.index.droplevel("player").unique()
        )
        self.assertTrue(clocks.consistent_phases.between(1, 64).all())

    def test_refined_odds(self):
        odds = table()
        self.assertEqual(len(odds), 3150)
        f = refined_prediction(load_model())
        tiers = [700, 2200, 4500]
        for (level, t, c, plant, i, j), value in odds.items():
            tail = plant, tiers[i], tiers[j]
            self.assertEqual(f((level, t, c, *tail)), value)
            self.assertLessEqual(f((level, t - 1, c, *tail)), value)
            self.assertGreaterEqual(f((level, t, c - 1, *tail)), value)
        self.assertTrue(0 < f(("unknown", 5, 5, 0, 5000, 5000)) < 1)

    def test_rio_metrics(self):
        df = pd.read_csv("fourth.csv")
        keys = ["match", "map", "player"]
        self.assertEqual(set(df.match), RIO_IDS)
        self.assertEqual(len(df), 700)
        self.assertFalse(df.duplicated(keys).any())
        original = pd.read_csv("rio.csv")
        retained = keys + ["rounds", "swing", "rating", "kast", "model", "url"]
        pd.testing.assert_frame_equal(df[retained], original[retained])
        self.assertEqual((abs(df.kast - df.kast_v4) < 0.051).sum(), 680)
        self.assertAlmostEqual(abs(df.rating - df.rating_v4).mean(), 0.039976, places=6)
        self.assertAlmostEqual(abs(df.swing - df.swing_v4).mean(), 0.558402, places=6)
        self.assertAlmostEqual(r2_score(df.swing, df.swing_v4), 0.976831, places=6)
        np.testing.assert_allclose(
            bootstrap(df),
            [[0.969554, 0.508223, 0.082301], [0.982284, 0.616942, 0.153475]],
            atol=1e-6,
        )
