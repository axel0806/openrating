package openrating

import "math"

type amounts map[string]float64

// Add a signed amount in proportion to positive contributions.
func (a amounts) distribute(value float64, weights amounts) {
	total := 0.0
	for _, v := range weights {
		total += max(0, v)
	}
	if total > 0 {
		for p, v := range weights {
			if v > 0 {
				a[p] += value * v / total
			}
		}
	}
}

type elimination struct {
	killer, victim string
	tick           int
	loss           float64
}

// A return kill is eligible for all clock phases through five seconds,
// then for progressively fewer phases up to six seconds.
func (k elimination) eligible(tick int) float64 {
	return min(1, max(0, 6-float64(tick-k.tick)/64))
}

func (e Death) credit(past []elimination) amounts {
	a := e.Killer
	shares := amounts{a: 1}
	var first, last *elimination
	for i, k := range past {
		if k.killer == e.Victim && k.eligible(e.Tick) > 0 {
			if first == nil {
				first = &past[i]
			}
			last = &past[i]
		}
	}
	q := 0.0
	if last != nil {
		q = last.eligible(e.Tick)
		shares[a] -= .4 * q
		shares[last.victim] += .4 * q
		if first != last {
			shift := .2 * first.eligible(e.Tick)
			shares[last.victim] -= shift
			shares[first.victim] += shift
		}
	}
	if e.Flash != "" {
		shares[a] -= .1
		shares[e.Flash] += .1
	}
	damage := amounts{}
	for id, d := range e.Damage {
		if d > 0 {
			damage[id] = float64(d)
		}
	}
	if len(damage) > 0 {
		pool := .60*(1-q) + .36*q
		shares[a] -= pool
		shares.distribute(pool, damage)
	}
	return shares
}

func (r Round) ledger(level string, side map[string]string) amounts {
	s := state{level, 5, 5, 0, tier(r.Teams["t"]), tier(r.Teams["ct"])}
	alive := map[string]bool{}
	for p := range side {
		alive[p] = true
	}
	paid, cost, net := amounts{}, amounts{}, amounts{}
	var past []elimination
	before := s.probability()
	plant := func() {
		s.plant = 1
		after := s.probability()
		for team, pool := range map[string]amounts{"t": paid, "ct": cost} {
			change := after - before
			if team == "ct" {
				change = -change
			}
			weights := amounts{}
			for p := range r.Teams[team] {
				if pool[p] > 0 {
					weights[p] = pool[p]
				}
			}
			if len(weights) == 0 {
				for p := range r.Teams[team] {
					weights[p] = 1
				}
			}
			net.distribute(change, weights)
		}
		clear(paid)
		before = after
	}
	clutch := ""
	for _, e := range r.Events {
		if e.Tick > r.End {
			break
		}
		if s.plant == 0 && r.Plant > 0 && e.Tick > r.Plant {
			plant()
		}
		if s.plant == 1 && r.Winner == "t" && !e.Defusing {
			deadline := 30
			if e.Kit {
				deadline = 35
			}
			if e.Tick-r.Plant > deadline*64 {
				break
			}
		}
		a, b := e.Killer, e.Victim
		if !alive[b] {
			continue
		}
		delete(alive, b)
		sign := 1.0
		if side[b] == "ct" {
			s.ct--
		} else {
			s.t--
			sign = -1
		}
		if s.ct > 0 && s.t > 0 && ((r.Winner == "t" && s.t == 1) || (r.Winner == "ct" && s.ct == 1)) {
			for p := range alive {
				if side[p] == r.Winner {
					clutch = p
				}
			}
		}
		after := s.probability()
		delta := max(0, sign*(after-before))
		if a != "" {
			for p, w := range e.credit(past) {
				paid[p] += w * delta
				net[p] += w * delta
			}
			net[b] -= delta
			cost[b] += delta
			// Failed trade transfers cost between consecutive victims of one player.
			for i := len(past) - 1; i >= 0; i-- {
				k := past[i]
				if k.killer == a {
					refund := k.eligible(e.Tick) * (.24*k.loss + .08*delta)
					net[k.victim] += refund
					net[b] -= refund
					break
				}
			}
			past = append(past, elimination{a, b, e.Tick, delta})
		} else if e.Friendly != "" {
			tk := model.Shares["tk"]
			net[e.Friendly] -= tk * delta
			net[b] -= (1 - tk) * delta
		}
		before = after
		if s.ct == 0 || (s.t == 0 && s.plant == 0) {
			break
		}
	}
	if r.Plant > 0 && s.plant == 0 && s.t > 0 && s.ct > 0 {
		plant()
	}
	losers, survivors, credit := amounts{}, amounts{}, amounts{}
	for p, team := range side {
		if team == r.Winner {
			credit[p] = paid[p]
			if alive[p] {
				survivors[p] = 1
			}
		} else if alive[p] {
			losers[p] = 1
		}
	}
	if len(losers) > 0 {
		pooled := amounts{}
		if clutch != "" {
			pooled[clutch]++
		}
		pooled.distribute(2, credit)
		if side[r.Defuser] == r.Winner {
			pooled[r.Defuser]++
		}
		pooled.distribute(1, survivors)
		if len(pooled) == 0 {
			for p := range r.Teams[r.Winner] {
				pooled[p] = 1
			}
		}
		residual := math.Abs(flag(r.Winner == "t") - before)
		net.distribute(residual, pooled)
		net.distribute(-residual, losers)
	}
	return net
}
