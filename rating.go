package openrating

import "strconv"

func flag(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

type totals struct {
	n        int
	phases   [64]int
	net      float64
	features amounts
}

func (t *totals) add(stats amounts, mask uint64, net float64) {
	if t.features == nil {
		t.features = amounts{}
	}
	t.n++
	for i := range t.phases {
		if mask&(uint64(1)<<i) != 0 {
			t.phases[i]++
		}
	}
	t.net += net
	for key, x := range stats {
		t.features[key] += x
	}
}

func (s *Score) kast(phases [64]int) {
	freq := map[int]int{}
	lo, hi, mode := s.Rounds, 0, 0
	for _, n := range phases {
		lo, hi = min(lo, n), max(hi, n)
		freq[n]++
		if freq[n] > freq[mode] || (freq[n] == freq[mode] && n > mode) {
			mode = n
		}
	}
	s.KAST = 100 * float64(mode) / float64(s.Rounds)
	s.MinKAST = 100 * float64(lo) / float64(s.Rounds)
	s.MaxKAST = 100 * float64(hi) / float64(s.Rounds)
}

func (t *totals) score() Score {
	if t.n == 0 {
		return Score{}
	}
	s := Score{Rounds: t.n, Swing: 100 * t.net / float64(t.n)}
	s.kast(t.phases)
	x := amounts{}
	for key, v := range t.features {
		x[key] = v / float64(t.n)
	}
	x["kast"] = s.KAST / 100
	x["swing"] = s.Swing / 10
	for _, key := range []string{"kills", "deaths", "kast", "swing", "multi", "damage", "save", "kill_edge", "death_edge"} {
		x[key+"_ct"] = x[key] * x["ct"]
		if key != "swing" {
			x[key+"_sq"] = x[key] * x[key]
		}
	}
	for _, k := range []int{-6, 0, 6, 15} {
		x["above_"+strconv.Itoa(k)] = max(0, (s.Swing-float64(k))/10)
	}
	s.Rating = model.Rating["intercept"]
	for key, v := range x {
		s.Rating += model.Rating[key] * v
	}
	return s
}

const everyPhase = ^uint64(0)

func tradeMask(previous, tick int) uint64 {
	if tick-previous <= 320 {
		return everyPhase
	}
	if tick-previous >= 384 {
		return 0
	}
	var mask uint64
	for phase := range 64 {
		if (tick+phase)/64-(previous+phase)/64 <= 5 {
			mask |= uint64(1) << phase
		}
	}
	return mask
}

// The rating regression uses the original 5.5 second trade feature.
// Displayed KAST considers every possible whole-second clock offset.
func (r Round) performance(side map[string]string) (map[string]amounts, map[string]uint64) {
	stats := map[string]amounts{}
	flags := map[string]uint64{}
	dead := map[string]bool{}
	value := func(p string) float64 { return min(1, float64(r.Teams[side[p]][p])/5000) }
	for p := range side {
		stats[p] = amounts{}
	}
	var past []Death
	for _, e := range r.Events {
		a, b := e.Killer, e.Victim
		stats[b]["deaths"] = 1
		if e.World {
			continue
		}
		dead[b] = true
		if side[e.Assist] != "" && side[e.Assist] != side[b] && e.Friendly != b {
			flags[e.Assist] = everyPhase
		}
		if a == "" {
			continue
		}
		flags[a] = everyPhase
		stats[a]["kills"]++
		diff := value(a) - value(b)
		stats[a]["kill_edge"] += diff
		stats[b]["death_edge"] -= diff
		stats[a]["own_value"] += value(a)
		stats[b]["lost_value"] += value(b)
		stats[a]["late"] += flag(e.Tick > r.End)
		if side[e.Flash] != "" {
			stats[e.Flash]["flash"]++
		}
		if side[e.Assist] != "" {
			stats[e.Assist]["assists"]++
		}
		available := everyPhase
		traded := false
		for _, prior := range past {
			if prior.Killer != b {
				continue
			}
			if !traded && e.Tick-prior.Tick <= 352 {
				stats[prior.Victim]["traded"] = 1
				traded = true
			}
			phases := tradeMask(prior.Tick, e.Tick)
			flags[prior.Victim] |= available & phases
			available &^= phases
		}
		past = append(past, e)
	}
	for p, s := range side {
		if !dead[p] {
			flags[p] = everyPhase
		}
		x := stats[p]
		x["save"] = flag(x["deaths"] == 0 && r.Winner != s)
		x["won"] = flag(r.Winner == s)
		x["ct"] = flag(s == "ct")
		x["damage"] = float64(r.Dealt[p]) / 100
		x["multi"] = max(0, x["kills"]-1)
		x["triple"] = max(0, x["kills"]-2)
		x["clean"] = flag(x["deaths"] == 0 && x["kills"] == 0)
	}
	return stats, flags
}
