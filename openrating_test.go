package openrating

import (
	"encoding/json"
	"io"
	"math"
	"os"
	"testing"
)

func TestScores(t *testing.T) {
	if len(odds) != 3600 {
		t.Fatal("missing states")
	}
	r := Round{Teams: map[string]map[string]int{
		"t":  {"a": 4000, "b": 4000, "c": 4000, "d": 4000, "e": 4000},
		"ct": {"f": 4000, "g": 4000, "h": 4000, "i": 4000, "j": 4000}},
		Winner: "t", End: 1000, Events: []Death{{Killer: "a", Victim: "f", Tick: 10}, {Killer: "h", Victim: "a", Tick: 362}}}
	scores, err := Analyze("de_mirage", []Round{r})
	if err != nil {
		t.Fatal(err)
	}
	if len(scores) != 10 || scores["a"].T.KAST != 100 || scores["f"].CT.MinKAST != 0 || scores["f"].All.MaxKAST != 100 {
		t.Fatal(scores)
	}
	balance := 0.0
	for _, s := range scores {
		balance += s.All.Swing
	}
	if math.Abs(balance) > 1e-9 {
		t.Fatal(balance)
	}
	delete(r.Teams["ct"], "j")
	if _, err := Analyze("mirage", []Round{r}); err == nil {
		t.Fatal("invalid teams accepted")
	}
}

func TestPythonParity(t *testing.T) {
	path := os.Getenv("OPENRATING_FIXTURES")
	if path == "" {
		t.Skip("run python go_parity.py to generate fixtures")
	}
	file, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	dec := json.NewDecoder(file)
	checked := 0
	for {
		var item struct {
			Level    string
			Rounds   []Round
			Expected map[string]map[string]map[string]float64
		}
		if err := dec.Decode(&item); err == io.EOF {
			break
		} else if err != nil {
			t.Fatal(err)
		}
		scores, err := Analyze(item.Level, item.Rounds)
		if err != nil {
			t.Fatalf("%s after %d scores: %v", item.Level, checked, err)
		}
		if len(item.Expected) != len(scores) {
			t.Fatal("unexpected lineup")
		}
		for id, rows := range item.Expected {
			s := scores[id]
			for team, x := range map[string]Score{"all": s.All, "t": s.T, "ct": s.CT} {
				want := rows[team]
				for key, v := range map[string]float64{"rounds": float64(x.Rounds), "kast": x.KAST, "min_kast": x.MinKAST, "max_kast": x.MaxKAST, "rating": x.Rating, "swing": x.Swing} {
					if math.Abs(v-want[key]) > 1e-8 || math.IsNaN(v) {
						t.Fatalf("%s %s %s %s after %d scores: got %.9f want %.9f", item.Level, id, team, key, checked, v, want[key])
					}
				}
				checked++
			}
		}
	}
	if checked == 0 {
		t.Fatal("no fixtures")
	}
	t.Logf("Matched %d player splits", checked)
}
