package metrics

import (
	"math"
	"testing"

	"github.com/jayyyyqwq/recbench/internal/data"
	"github.com/jayyyyqwq/recbench/internal/models"
)

type fixed struct {
	name string
	recs map[int32][]int32
}

func (f fixed) Name() string                     { return f.name }
func (f fixed) Fit([]data.Row, int)              {}
func (f fixed) Recommend(u int32, k int) []int32 { return f.recs[u][:min(k, len(f.recs[u]))] }

func TestEvaluate(t *testing.T) {
	train := []data.Row{{User: 0, Item: 0, TS: 1}, {User: 1, Item: 1, TS: 1}}
	test := []data.Row{
		{User: 0, Item: 2, TS: 9}, // warm user, wants item 2
		{User: 0, Item: 0, TS: 9}, // already seen in training, not relevant
		{User: 2, Item: 3, TS: 9}, // cold user, wants item 3
	}
	m := fixed{"fixed", map[int32][]int32{0: {5, 2}, 2: {4}}}
	rep := Evaluate(train, test, 6, 2, []models.Model{m})

	if rep.EvalUsers != 2 || rep.ColdUsers != 1 || rep.Catalogue != 2 {
		t.Fatalf("unexpected report header %+v", rep)
	}
	r := rep.Models[0]
	if r.HitRate != 0.5 || r.HitRateWarm != 1 || r.HitRateCold != 0 {
		t.Fatalf("unexpected hit rates %+v", r)
	}
	// user 0 hit at rank 2: 1/log2(3); one relevant item so IDCG = 1.
	if want := (1 / math.Log2(3)) / 2; math.Abs(r.NDCG-want) > 1e-9 {
		t.Fatalf("NDCG = %v, want %v", r.NDCG, want)
	}
	// recommended {5, 2, 4}, catalogue {0, 1}: coverage counts any item shown.
	if r.Coverage != 1.5 {
		t.Fatalf("coverage = %v", r.Coverage)
	}
}

func TestBootstrapDiffDetectsRealGapAndNoGap(t *testing.T) {
	n := 400
	a, b, same := make([]float64, n), make([]float64, n), make([]float64, n)
	for i := range n {
		if i%2 == 0 {
			a[i] = 1
		}
		if i%5 == 0 {
			b[i] = 1
		}
		same[i] = a[i]
	}
	mean, lo, hi := BootstrapDiff(a, b, 500, 1)
	if lo <= 0 || mean < lo || mean > hi {
		t.Fatalf("expected a clearly positive interval, got %v [%v, %v]", mean, lo, hi)
	}
	mean, lo, hi = BootstrapDiff(a, same, 500, 1)
	if mean != 0 || lo != 0 || hi != 0 {
		t.Fatalf("identical models must have a zero interval, got %v [%v, %v]", mean, lo, hi)
	}
}

func TestBootstrapDiffRejectsBadInput(t *testing.T) {
	if m, l, h := BootstrapDiff([]float64{1}, []float64{1, 2}, 100, 1); m != 0 || l != 0 || h != 0 {
		t.Fatal("mismatched lengths should return zeros")
	}
}
