import unittest
from itertools import product

import pandas as pd

from openrating import RIO_IDS, TRAIN_IDS, analyze, load_model
from performance import round_stats
from second import ledger, prediction, trade_event
from swing import MAPS

cfg = load_model()
f = prediction(cfg)


def example():
    return {
        "teams": {
            "t": dict.fromkeys("abcde", 4500),
            "ct": dict.fromkeys("fghij", 4500),
        },
        "plant": 240,
        "end": 3000,
        "winner": "t",
        "defuser": "",
        "dealt": {},
        "events": [
            {
                "tick": 120,
                "killer": "a",
                "victim": "f",
                "assist": "",
                "flash": "",
                "kit": False,
                "damage": {"a": 80, "b": 20},
            }
        ],
    }


class Reconstruction(unittest.TestCase):
    def test_tables(self):
        df = pd.read_csv("probabilities.csv")
        self.assertEqual(len(df), 3150)
        tiers = [700, 2200, 4500]
        for row, key in zip(
            df.itertuples(),
            product(MAPS, range(1, 6), range(1, 6), range(2), range(3), range(3)),
            strict=True,
        ):
            self.assertEqual(tuple(row[1:7]), key)
            level, t, c, b, i, j = key
            x, y = tiers[i], tiers[j]
            p = f((level, t, c, b, x, y))
            self.assertAlmostEqual(row.fitted, p, places=7)
            self.assertLessEqual(f((level, t - 1, c, b, x, y)), p)
            self.assertGreaterEqual(f((level, t, c - 1, b, x, y)), p)
            self.assertTrue(0 <= row.t_wins <= row.rounds)

    def test_plant_and_balance(self):
        r = example()
        trace = []
        net = ledger("mirage", r, f, cfg, trace)
        self.assertAlmostEqual(sum(net.values()), 0)
        self.assertAlmostEqual(sum(trace[0][-1].values()), 0)
        self.assertAlmostEqual(
            trace[0][-1]["b"],
            0.2 * cfg["shares"]["damage"] * 100 * (trace[0][2] - trace[0][1]),
        )
        without = ledger("mirage", dict(r, plant=None), f, cfg)
        self.assertLess(net["f"], without["f"])
        self.assertGreater(net["a"], 0)
        self.assertEqual([e[3] for e in trace[1:]], ["Plant", "Round settlement"])
        for player, total in net.items():
            self.assertAlmostEqual(
                total * 100, sum(e[-1].get(player, 0) for e in trace)
            )

    def test_trade_and_assist(self):
        r = example()
        e = r["events"][0]
        chain = [
            e,
            dict(e, tick=130, victim="g"),
            dict(e, tick=504, killer="h", victim="a"),
        ]
        self.assertEqual(trade_event(chain[2], chain[:2], 6)["victim"], "f")
        self.assertEqual(
            trade_event(dict(chain[2], tick=505), chain[:2], 6)["victim"], "g"
        )
        r["events"] = [
            dict(e, assist="b", flash="c"),
            dict(e, tick=700, killer="h", victim="b"),
            dict(e, tick=710, killer="h", victim="c"),
        ]
        rows = round_stats(r)
        self.assertEqual(rows["b"]["kast"], 1)
        self.assertEqual(rows["c"]["kast"], 0)

    def test_side_weighting(self):
        a, b = example(), example()
        b["teams"] = {"t": a["teams"]["ct"], "ct": a["teams"]["t"]}
        b["events"] = []
        result = analyze("mirage", [a, a, b], cfg)
        for row in result.values():
            for col in ["rating", "swing", "kast"]:
                self.assertAlmostEqual(
                    row["all"][col],
                    sum(row[s][col] * row[s]["rounds"] for s in ["t", "ct"]) / 3,
                )

    def test_independent_results(self):
        train = pd.read_csv("observations.csv")
        test = pd.read_csv("rio_labels.csv")
        self.assertEqual(set(train.match), TRAIN_IDS)
        self.assertEqual(set(test.match), RIO_IDS)
        self.assertTrue(TRAIN_IDS.isdisjoint(RIO_IDS))
        keys = ["match", "map", "player"]
        for d in [train, test]:
            self.assertFalse(d.duplicated([*keys, "side"]).any())
            allrows = d[d.side == "all"].set_index(keys)
            parts = d[d.side != "all"]
            for metric in ["swing", "rating"]:
                avg = (parts[metric] * parts.rounds).groupby(
                    [parts[k] for k in keys]
                ).sum() / allrows.rounds
                self.assertLessEqual(abs(avg - allrows[metric]).max(), 0.010001)
        out = pd.read_csv("rio.csv")
        self.assertEqual(len(out), 700)
        pd.testing.assert_frame_equal(
            test[test.side == "all"].reset_index(drop=True), out[test.columns]
        )
        self.assertAlmostEqual(abs(out.swing - out.model).mean(), 0.6599, places=4)
        self.assertAlmostEqual(abs(out.rating - out.rating_v3).mean(), 0.0436, places=4)
        self.assertEqual((abs(out.rating - out.rating_v3) <= 0.10).sum(), 645)
