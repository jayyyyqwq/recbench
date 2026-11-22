// Package models holds the recommenders that recbench compares.
package models

import (
	"cmp"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/jayyyyqwq/recbench/internal/data"
)

// Model recommends items for a user. Item ids are dense integers.
type Model interface {
	Name() string
	// Fit learns from rows, which must be in time order.
	Fit(rows []data.Row, nItems int)
	// Recommend returns up to k items the user has not already interacted with.
	Recommend(user int32, k int) []int32
}

// history is the per-user list of items in time order, plus a seen set.
type history struct {
	items map[int32][]int32
	seen  map[int32]map[int32]struct{}
}

func newHistory(rows []data.Row) history {
	h := history{items: map[int32][]int32{}, seen: map[int32]map[int32]struct{}{}}
	for _, r := range rows {
		h.items[r.User] = append(h.items[r.User], r.Item)
		if h.seen[r.User] == nil {
			h.seen[r.User] = map[int32]struct{}{}
		}
		h.seen[r.User][r.Item] = struct{}{}
	}
	return h
}

func (h history) has(user, item int32) bool {
	_, ok := h.seen[user][item]
	return ok
}

// Known reports whether the user appears in the training data.
func (h history) known(user int32) bool { return len(h.items[user]) > 0 }

// --- Popularity ---

// Popularity recommends the items the most distinct users touched.
type Popularity struct {
	h      history
	ranked []int32
}

func (*Popularity) Name() string { return "popularity" }

func (p *Popularity) Fit(rows []data.Row, nItems int) {
	p.h = newHistory(rows)
	counts := make([]int, nItems)
	for _, seen := range p.h.seen {
		for it := range seen {
			counts[it]++
		}
	}
	p.ranked = rankByCount(counts)
}

func (p *Popularity) Recommend(user int32, k int) []int32 {
	return takeUnseen(p.ranked, p.h, user, k)
}

func rankByCount(counts []int) []int32 {
	ids := make([]int32, 0, len(counts))
	for i, c := range counts {
		if c > 0 {
			ids = append(ids, int32(i))
		}
	}
	slices.SortStableFunc(ids, func(a, b int32) int { return cmp.Compare(counts[b], counts[a]) })
	return ids
}

func takeUnseen(ranked []int32, h history, user int32, k int) []int32 {
	out := make([]int32, 0, k)
	for _, it := range ranked {
		if !h.has(user, it) {
			if out = append(out, it); len(out) == k {
				break
			}
		}
	}
	return out
}

// --- Random ---

// Random is the floor: any model below it is broken.
type Random struct {
	h     history
	items []int32
	seed  uint64
}

func NewRandom(seed uint64) *Random { return &Random{seed: seed} }

func (*Random) Name() string { return "random" }

func (r *Random) Fit(rows []data.Row, nItems int) {
	r.h = newHistory(rows)
	present := make([]bool, nItems)
	for _, row := range rows {
		present[row.Item] = true
	}
	r.items = r.items[:0]
	for i, ok := range present {
		if ok {
			r.items = append(r.items, int32(i))
		}
	}
}

func (r *Random) Recommend(user int32, k int) []int32 {
	rng := rand.New(rand.NewPCG(r.seed, uint64(user)))
	order := slices.Clone(r.items)
	rng.Shuffle(len(order), func(i, j int) { order[i], order[j] = order[j], order[i] })
	return takeUnseen(order, r.h, user, k)
}

// --- Item-item nearest neighbours ---

// ItemKNN scores an item by its cosine similarity to what the user touched
// recently. Users with no history get the popularity list.
type ItemKNN struct {
	Neighbours int // similar items kept per item
	Recent     int // how many of the user's latest items are used
	h          history
	pop        Popularity
	sim        [][]neighbour
}

type neighbour struct {
	item int32
	sim  float32
}

func NewItemKNN() *ItemKNN { return &ItemKNN{Neighbours: 50, Recent: 20} }

func (*ItemKNN) Name() string { return "item-knn" }

func (m *ItemKNN) Fit(rows []data.Row, nItems int) {
	m.h = newHistory(rows)
	m.pop.Fit(rows, nItems)

	itemUsers := make([]int, nItems)
	co := make([]map[int32]int32, nItems)
	for u := range m.h.seen {
		basket := make([]int32, 0, len(m.h.seen[u]))
		for it := range m.h.seen[u] {
			basket = append(basket, it)
			itemUsers[it]++
		}
		for _, a := range basket {
			if co[a] == nil {
				co[a] = map[int32]int32{}
			}
			for _, b := range basket {
				if a != b {
					co[a][b]++
				}
			}
		}
	}

	m.sim = make([][]neighbour, nItems)
	for a := range co {
		list := make([]neighbour, 0, len(co[a]))
		for b, n := range co[a] {
			s := float64(n) / math.Sqrt(float64(itemUsers[a])*float64(itemUsers[b]))
			list = append(list, neighbour{b, float32(s)})
		}
		slices.SortFunc(list, func(x, y neighbour) int {
			if c := cmp.Compare(y.sim, x.sim); c != 0 {
				return c
			}
			return cmp.Compare(x.item, y.item)
		})
		m.sim[a] = list[:min(len(list), m.Neighbours)]
	}
}

func (m *ItemKNN) Recommend(user int32, k int) []int32 {
	hist := m.h.items[user]
	if len(hist) == 0 {
		return m.pop.Recommend(user, k)
	}
	hist = hist[max(0, len(hist)-m.Recent):]

	scores := map[int32]float32{}
	for _, it := range hist {
		for _, n := range m.sim[it] {
			if !m.h.has(user, n.item) {
				scores[n.item] += n.sim
			}
		}
	}
	type scored struct {
		item  int32
		score float32
	}
	ranked := make([]scored, 0, len(scores))
	for it, s := range scores {
		ranked = append(ranked, scored{it, s})
	}
	slices.SortFunc(ranked, func(a, b scored) int {
		if c := cmp.Compare(b.score, a.score); c != 0 {
			return c
		}
		return cmp.Compare(a.item, b.item)
	})

	out := make([]int32, 0, k)
	for _, s := range ranked {
		if out = append(out, s.item); len(out) == k {
			return out
		}
	}
	// Top up from popularity when the neighbourhood is too small.
	for _, it := range m.pop.Recommend(user, k+len(out)) {
		if len(out) == k {
			break
		}
		if !slices.Contains(out, it) {
			out = append(out, it)
		}
	}
	return out
}

// Known reports whether the user has any training history.
func (m *ItemKNN) Known(user int32) bool { return m.h.known(user) }
