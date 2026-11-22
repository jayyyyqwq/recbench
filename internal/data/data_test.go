package data

import (
	"bytes"
	"slices"
	"strings"
	"testing"
)

func TestCSVRoundTrip(t *testing.T) {
	in := "user,item,ts\nu1,a,10\nu2,b,20\nu1,b,30\n"
	d, err := ReadCSV(strings.NewReader(in))
	if err != nil {
		t.Fatal(err)
	}
	if len(d.Users) != 2 || len(d.Items) != 2 || len(d.Rows) != 3 {
		t.Fatalf("unexpected dataset %+v", d)
	}
	var out bytes.Buffer
	if err := d.WriteCSV(&out); err != nil {
		t.Fatal(err)
	}
	if out.String() != in {
		t.Fatalf("round trip changed the data:\n%s", out.String())
	}
}

func TestReadCSVErrors(t *testing.T) {
	for name, in := range map[string]string{
		"empty":      "",
		"bad header": "a,b,c\n1,2,3\n",
		"bad ts":     "user,item,ts\nu,i,soon\n",
		"no rows":    "user,item,ts\n",
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := ReadCSV(strings.NewReader(in)); err == nil {
				t.Fatal("expected an error")
			}
		})
	}
}

func TestSplitAtIsTemporal(t *testing.T) {
	d := &Dataset{Rows: []Row{{0, 0, 5}, {0, 1, 1}, {1, 0, 9}, {1, 1, 3}, {2, 2, 7}}}
	train, test, cutoff := d.SplitAt(0.6)
	for _, r := range train {
		if r.TS >= cutoff {
			t.Fatalf("train row %+v is not before the cutoff %d", r, cutoff)
		}
	}
	for _, r := range test {
		if r.TS < cutoff {
			t.Fatalf("test row %+v is before the cutoff %d", r, cutoff)
		}
	}
	if len(train)+len(test) != len(d.Rows) {
		t.Fatal("rows were lost in the split")
	}
}

func TestGenerateIsDeterministicAndSorted(t *testing.T) {
	cfg := GenConfig{Users: 50, Items: 40, Clusters: 3, EventsPerUser: 5, ColdShare: 0.3, Seed: 1}
	a, b := Generate(cfg), Generate(cfg)
	if !slices.Equal(a.Rows, b.Rows) {
		t.Fatal("same seed must give the same log")
	}
	if !slices.IsSortedFunc(a.Rows, func(x, y Row) int { return int(x.TS - y.TS) }) {
		t.Fatal("rows must be in time order")
	}
	cfg.Seed = 2
	if slices.Equal(a.Rows, Generate(cfg).Rows) {
		t.Fatal("different seeds should differ")
	}
}

func TestReadCSVSortsRowsByTime(t *testing.T) {
	d, err := ReadCSV(strings.NewReader("user,item,ts\nu,a,30\nu,b,10\nu,c,20\n"))
	if err != nil {
		t.Fatal(err)
	}
	got := []int64{d.Rows[0].TS, d.Rows[1].TS, d.Rows[2].TS}
	if !slices.IsSorted(got) {
		t.Fatalf("rows must come back in time order, got %v", got)
	}
}

func TestGenConfigValidation(t *testing.T) {
	ok := GenConfig{Users: 5, Items: 5, Clusters: 2, EventsPerUser: 3, ColdShare: 0.2}
	if err := ok.Validate(); err != nil {
		t.Fatal(err)
	}
	for name, bad := range map[string]GenConfig{
		"no clusters": {Users: 5, Items: 5, Clusters: 0, EventsPerUser: 3},
		"no events":   {Users: 5, Items: 5, Clusters: 2, EventsPerUser: 0},
		"no items":    {Users: 5, Items: 0, Clusters: 2, EventsPerUser: 3},
		"too many":    {Users: 5, Items: 5, Clusters: 9, EventsPerUser: 3},
		"cold > 1":    {Users: 5, Items: 5, Clusters: 2, EventsPerUser: 3, ColdShare: 1.5},
	} {
		if bad.Validate() == nil {
			t.Errorf("%s should be rejected", name)
		}
	}
}
