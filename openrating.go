// Package openrating estimates CS2 player impact from ordered server replay events.
// It uses the same event schema and model files as the Python reference scorer.
package openrating

import (
	"bytes"
	_ "embed"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

const Version = "1.0.0"

// Round uses 64 Hz replay ticks and stable player identifiers. Teams maps
// "t" and "ct" to the players' equipment values when freeze time ends.
// Use a zero Plant tick when the bomb was never planted. Dealt is enemy HP damage.
type Round struct {
	Teams           map[string]map[string]int
	Winner, Defuser string
	End, Plant      int
	Events          []Death
	Dealt           map[string]int
}

// Death includes damage by attacker, capped at the victim's remaining health.
// Set either Killer for an enemy kill or Friendly for a team kill or suicide.
// Flash and Assist are separate kinds of assists.
type Death struct {
	Tick                                    int
	Killer, Victim, Friendly, Assist, Flash string
	World, Kit, Defusing                    bool
	Damage                                  map[string]int
}

// Score reports Swing in percentage points per round and KAST in percent.
type Score struct {
	Rounds              int
	Rating, Swing, KAST float64
	MinKAST, MaxKAST    float64
}
type Splits struct {
	All, T, CT Score
}

//go:embed refined.csv
var probabilities []byte

//go:embed openrating.json
var weights []byte

//go:embed neutral.json
var neutral []byte

var model struct {
	Rating map[string]float64
	Shares map[string]float64
}

type state struct {
	level                     string
	t, ct, plant, tBuy, ctBuy int
}

var odds = map[state]float64{}

func init() {
	if err := json.Unmarshal(weights, &model); err != nil {
		panic(err)
	}
	rows, err := csv.NewReader(bytes.NewReader(probabilities)).ReadAll()
	if err != nil {
		panic(err)
	}
	for _, row := range rows[1:] {
		var v [5]int
		for i := range v {
			v[i], err = strconv.Atoi(row[i+1])
			if err != nil {
				panic(err)
			}
		}
		p, err := strconv.ParseFloat(row[10], 64)
		if err != nil {
			panic(err)
		}
		odds[state{row[0], v[0], v[1], v[2], v[3], v[4]}] = p
	}
	var fallback []float64
	if err := json.Unmarshal(neutral, &fallback); err != nil {
		panic(err)
	}
	for i, p := range fallback {
		odds[state{"", 1 + i/90, 1 + i/18%5, i / 9 % 2, i / 3 % 3, i % 3}] = p
	}
}

func (s state) probability() float64 {
	if s.ct == 0 {
		return 1
	}
	if s.t == 0 {
		return 0
	}
	if p, ok := odds[s]; ok {
		return p
	}
	s.level = ""
	return odds[s]
}

func tier(team map[string]int) int {
	total := 0
	for _, v := range team {
		total += v
	}
	if total < 5000 {
		return 0
	}
	if total < 16450 {
		return 1
	}
	return 2
}

// Analyze scores one complete 5v5 map, combining overtime with each player's
// corresponding side. A side with no rounds has a zero Score.
func Analyze(level string, rounds []Round) (map[string]Splits, error) {
	if len(rounds) == 0 {
		return nil, errors.New("no rounds")
	}
	level = strings.TrimPrefix(level, "de_")
	type player struct{ t, ct totals }
	players := map[string]*player{}
	for i, r := range rounds {
		side, err := r.validate()
		if err != nil {
			return nil, fmt.Errorf("round %d: %w", i+1, err)
		}
		net := r.ledger(level, side)
		stats, flags := r.performance(side)
		for id, s := range side {
			if i == 0 {
				players[id] = &player{}
			}
			p := players[id]
			if p == nil {
				return nil, errors.New("lineup changed")
			}
			dst := &p.t
			if s == "ct" {
				dst = &p.ct
			}
			dst.add(stats[id], flags[id], net[id])
		}
	}
	scores := map[string]Splits{}
	for id, p := range players {
		t, c := p.t.score(), p.ct.score()
		all := Score{Rounds: len(rounds)}
		all.Rating = (t.Rating*float64(t.Rounds) + c.Rating*float64(c.Rounds)) / float64(all.Rounds)
		all.Swing = 100 * (p.t.net + p.ct.net) / float64(all.Rounds)
		phases := p.t.phases
		for i, n := range p.ct.phases {
			phases[i] += n
		}
		all.kast(phases)
		scores[id] = Splits{all, t, c}
	}
	return scores, nil
}

func (r Round) validate() (map[string]string, error) {
	if r.End <= 0 || (r.Winner != "ct" && r.Winner != "t") || r.Plant < 0 || r.Plant > r.End {
		return nil, errors.New("invalid round outcome or timing")
	}
	side := map[string]string{}
	for _, s := range []string{"t", "ct"} {
		if len(r.Teams[s]) != 5 {
			return nil, errors.New("expected five players per side")
		}
		for id := range r.Teams[s] {
			if id == "" || side[id] != "" {
				return nil, errors.New("invalid player ID")
			}
			side[id] = s
		}
	}
	last := 0
	for _, e := range r.Events {
		if e.Tick < last || side[e.Victim] == "" || (e.Killer != "" && (side[e.Killer] == "" || side[e.Killer] == side[e.Victim])) {
			return nil, errors.New("invalid death event")
		}
		last = e.Tick
	}
	return side, nil
}
