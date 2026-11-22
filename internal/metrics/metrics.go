// Package metrics scores recommenders on held-out future interactions.
package metrics

import (
	"math"
	"math/rand/v2"
	"slices"

	"github.com/jayyyyqwq/recbench/internal/data"
	"github.com/jayyyyqwq/recbench/internal/models"
)

// ModelReport is one model's results over the same evaluation users.
type ModelReport struct {
	Name        string
	HitRate     float64
	HitRateWarm float64 // users with training history
	HitRateCold float64 // users the model has never seen
	NDCG        float64
	Coverage    float64 // distinct items recommended / catalogue size
	Hits        []float64
}

type Report struct {
	K         int
	EvalUsers int
	ColdUsers int
	Catalogue int
	Models    []ModelReport
}

// Evaluate fits every model on train and scores it on test. A test user counts
// if they touched at least one item in the test period that they had not
// touched in training.
func Evaluate(train, test []data.Row, nItems, k int, ms []models.Model) Report {
	trainSeen := map[int32]map[int32]struct{}{}
	catalogue := map[int32]struct{}{}
	for _, r := range train {
		if trainSeen[r.User] == nil {
			trainSeen[r.User] = map[int32]struct{}{}
		}
		trainSeen[r.User][r.Item] = struct{}{}
		catalogue[r.Item] = struct{}{}
	}

	relevant := map[int32]map[int32]struct{}{}
	for _, r := range test {
		if _, seen := trainSeen[r.User][r.Item]; seen {
			continue
		}
		if relevant[r.User] == nil {
			relevant[r.User] = map[int32]struct{}{}
		}
		relevant[r.User][r.Item] = struct{}{}
	}
	users := make([]int32, 0, len(relevant))
	for u := range relevant {
		users = append(users, u)
	}
	slices.Sort(users)

	rep := Report{K: k, EvalUsers: len(users), Catalogue: len(catalogue)}
	cold := make([]bool, len(users))
	for i, u := range users {
		if len(trainSeen[u]) == 0 {
			cold[i] = true
			rep.ColdUsers++
		}
	}

	for _, m := range ms {
		m.Fit(train, nItems)
		mr := ModelReport{Name: m.Name(), Hits: make([]float64, len(users))}
		recommended := map[int32]struct{}{}
		var warmHits, coldHits float64
		for i, u := range users {
			recs := m.Recommend(u, k)
			rel := relevant[u]
			dcg := 0.0
			for rank, it := range recs {
				recommended[it] = struct{}{}
				if _, ok := rel[it]; ok {
					mr.Hits[i] = 1
					dcg += 1 / math.Log2(float64(rank)+2)
				}
			}
			mr.NDCG += dcg / idcg(min(len(rel), k))
			if cold[i] {
				coldHits += mr.Hits[i]
			} else {
				warmHits += mr.Hits[i]
			}
		}
		n := float64(len(users))
		mr.HitRate = sum(mr.Hits) / n
		mr.NDCG /= n
		mr.HitRateWarm = ratio(warmHits, n-float64(rep.ColdUsers))
		mr.HitRateCold = ratio(coldHits, float64(rep.ColdUsers))
		mr.Coverage = float64(len(recommended)) / float64(len(catalogue))
		rep.Models = append(rep.Models, mr)
	}
	return rep
}

func idcg(n int) float64 {
	total := 0.0
	for r := range n {
		total += 1 / math.Log2(float64(r)+2)
	}
	return total
}

func sum(xs []float64) float64 {
	t := 0.0
	for _, x := range xs {
		t += x
	}
	return t
}

func ratio(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}

// BootstrapDiff estimates mean(a) - mean(b) over the same users and a 95%
// interval, by resampling users with replacement. If the interval contains 0,
// the models are not distinguishable on this data.
func BootstrapDiff(a, b []float64, iters int, seed uint64) (mean, lo, hi float64) {
	n := len(a)
	if n == 0 || n != len(b) || iters < 2 {
		return 0, 0, 0
	}
	rng := rand.New(rand.NewPCG(seed, 1))
	diffs := make([]float64, iters)
	for i := range iters {
		var s float64
		for range n {
			j := rng.IntN(n)
			s += a[j] - b[j]
		}
		diffs[i] = s / float64(n)
	}
	slices.Sort(diffs)
	return (sum(a) - sum(b)) / float64(n), diffs[int(0.025*float64(iters))], diffs[int(0.975*float64(iters))-1]
}
