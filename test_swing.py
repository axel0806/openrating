import json
import unittest
from pathlib import Path

import pandas as pd

from study import labels, metrics
from swing import closing_shares, probability, score_round, split_kill, states

model = json.loads(Path("model.json").read_text())
predict = probability(model["weights"])
options = model["shares"]


def kill(tick, killer, victim):
    return {
        "tick": tick,
        "killer": killer,
        "victim": victim,
        "damage": {killer: 100},
        "kit": False,
        "flash": "",
    }


def fixture():
    return {
        "teams": {"t": {"a": 4500, "b": 4500}, "ct": {"c": 4500, "d": 4500}},
        "plant": None,
        "defuser": "",
        "winner": "t",
        "end": 9999,
        "events": [kill(64, "a", "c"), kill(384, "d", "a"), kill(450, "b", "d")],
    }


class SwingTest(unittest.TestCase):
    def test_credit(self):
        r = fixture()
        event = r["events"][1]
        event["damage"] = {"c": 30, "d": 70}
        event["flash"] = "c"
        paid = split_kill(event, r["events"][:1], **options)
        self.assertAlmostEqual(sum(paid.values()), 1)
        self.assertAlmostEqual(
            paid["c"],
            options["trade"] + options["trade_damage"] * 0.3 + options["flash"],
        )
        event["tick"] += 1
        self.assertAlmostEqual(
            split_kill(event, r["events"][:1], **options)["c"],
            options["damage"] * 0.3 + options["flash"],
        )

    def test_end(self):
        r = fixture()
        r["events"].append(kill(10000, "c", "b"))
        trace = []
        net = score_round("mirage", r, predict, trace=trace, **options)
        self.assertEqual(len(trace), 3)
        self.assertAlmostEqual(sum(net.values()), 0)
        self.assertEqual(trace[-1][2], 1)

    def test_no_negative_kill(self):
        r = fixture()
        r["events"] = r["events"][:1]
        net = score_round(
            "mirage", r, lambda state: state[2] / 5, terminal=False, **options
        )
        self.assertEqual(net["a"], 0)

    def test_kit_and_defusing(self):
        r = fixture()
        r["plant"] = 10
        late = kill(10 + 64 * 32, "a", "c")
        r["events"] = [late]
        self.assertEqual(len(list(states("mirage", r))), 2)
        late["kit"] = True
        self.assertEqual(len(list(states("mirage", r))), 3)
        late["tick"] += 4 * 64
        self.assertEqual(len(list(states("mirage", r))), 2)
        late["defusing"] = True
        self.assertEqual(len(list(states("mirage", r))), 3)

    def test_closing(self):
        r = fixture()
        r["winner"] = "ct"
        r["defuser"] = "c"
        shares = closing_shares(r, {"c", "a"}, {"d": 0.3}, {"c": 1})
        self.assertAlmostEqual(shares["c"], 0.6)
        self.assertAlmostEqual(shares["d"], 0.4)
        r["events"] = []
        net = score_round("mirage", r, predict, **options)
        self.assertAlmostEqual(sum(net.values()), 0)
        self.assertLess(net["a"], 0)

    def test_buys_and_map(self):
        def opening(level, ct):
            return predict((level, 5, 4, 0, 4500, ct)) - predict(
                (level, 5, 5, 0, 4500, ct)
            )

        self.assertAlmostEqual(opening("mirage", 4500), 0.224815, places=4)
        self.assertGreater(opening("mirage", 4500), opening("mirage", 700))
        self.assertNotEqual(opening("mirage", 4500), opening("nuke", 4500))

    def test_friendly_penalty(self):
        r = fixture()
        death = kill(64, "", "a")
        death["friendly"] = "b"
        r["events"] = [death]
        values = score_round("mirage", r, predict, terminal=False, **options)
        self.assertAlmostEqual(values["a"], values["b"])
        self.assertLess(sum(values.values()), 0)
        death["friendly"] = ""
        self.assertEqual(
            sum(score_round("mirage", r, predict, terminal=False, **options).values()),
            0,
        )

    def test_equipment_order(self):
        for t in range(1, 6):
            for c in range(1, 6):
                for b in (0, 1):
                    chances = [
                        predict(("mirage", t, c, b, value, 2200))
                        for value in (700, 2200, 4500)
                    ]
                    self.assertEqual(chances, sorted(chances))

    def test_published_benchmark(self):
        hold = pd.read_csv("playoffs.csv")
        self.assertEqual(len(hold), 190)
        self.assertEqual(hold.match.nunique(), 7)
        self.assertEqual(
            set(hold.match),
            set(labels().query("match>=2394996").index.get_level_values(0)),
        )
        self.assertAlmostEqual(
            metrics(hold.swing, hold.predicted)["mae"], 0.9000, places=4
        )
        self.assertAlmostEqual(
            metrics(hold.rating, hold.rating_proxy)["mae"], 0.0685, places=4
        )
