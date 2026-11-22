// Package data reads, writes, generates and splits interaction logs.
package data

import (
	"cmp"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"strconv"
)

// Row is one interaction: a user touched an item at a time.
type Row struct {
	User, Item int32
	TS         int64
}

// Dataset maps readable ids to dense integers and holds the rows.
type Dataset struct {
	Users []string
	Items []string
	Rows  []Row
}

// ReadCSV reads a "user,item,ts" file with a header line.
func ReadCSV(r io.Reader) (*Dataset, error) {
	cr := csv.NewReader(r)
	header, err := cr.Read()
	if err != nil {
		return nil, fmt.Errorf("read header: %w", err)
	}
	if len(header) < 3 || header[0] != "user" || header[1] != "item" || header[2] != "ts" {
		return nil, errors.New(`header must start with "user,item,ts"`)
	}

	d := &Dataset{}
	users, items := map[string]int32{}, map[string]int32{}
	intern := func(ids map[string]int32, list *[]string, s string) int32 {
		if id, ok := ids[s]; ok {
			return id
		}
		id := int32(len(*list))
		ids[s] = id
		*list = append(*list, s)
		return id
	}
	for line := 2; ; line++ {
		rec, err := cr.Read()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("line %d: %w", line, err)
		}
		ts, err := strconv.ParseInt(rec[2], 10, 64)
		if err != nil {
			return nil, fmt.Errorf("line %d: bad ts %q", line, rec[2])
		}
		d.Rows = append(d.Rows, Row{
			User: intern(users, &d.Users, rec[0]),
			Item: intern(items, &d.Items, rec[1]),
			TS:   ts,
		})
	}
	if len(d.Rows) == 0 {
		return nil, errors.New("no interactions")
	}
	// Models read "the latest items" off the end of each history, so order is not optional.
	slices.SortStableFunc(d.Rows, func(a, b Row) int { return cmp.Compare(a.TS, b.TS) })
	return d, nil
}

func (d *Dataset) WriteCSV(w io.Writer) error {
	cw := csv.NewWriter(w)
	if err := cw.Write([]string{"user", "item", "ts"}); err != nil {
		return err
	}
	for _, r := range d.Rows {
		if err := cw.Write([]string{d.Users[r.User], d.Items[r.Item], strconv.FormatInt(r.TS, 10)}); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

// SplitAt cuts the log in time: rows before the q-quantile timestamp train,
// the rest test. Splitting by time means a model never sees the future.
func (d *Dataset) SplitAt(q float64) (train, test []Row, cutoff int64) {
	ts := make([]int64, len(d.Rows))
	for i, r := range d.Rows {
		ts[i] = r.TS
	}
	slices.Sort(ts)
	cutoff = ts[min(len(ts)-1, int(q*float64(len(ts))))]
	for _, r := range d.Rows {
		if r.TS < cutoff {
			train = append(train, r)
		} else {
			test = append(test, r)
		}
	}
	return train, test, cutoff
}

// GenConfig controls the synthetic generator.
type GenConfig struct {
	Users, Items, Clusters int
	EventsPerUser          int     // mean
	ColdShare              float64 // share of users who first appear in the last 10% of time
	Seed                   uint64
}

// Validate rejects settings the generator cannot honour.
func (c GenConfig) Validate() error {
	switch {
	case c.Users < 1 || c.Items < 1 || c.Clusters < 1 || c.EventsPerUser < 1:
		return errors.New("users, items, clusters and events must all be at least 1")
	case c.Clusters > c.Items:
		return errors.New("clusters cannot exceed items")
	case c.ColdShare < 0 || c.ColdShare > 1:
		return errors.New("cold must be between 0 and 1")
	}
	return nil
}

// Generate makes a log with the shape of real retail data: a few items are
// very popular, users have tastes, and many users arrive late.
func Generate(c GenConfig) *Dataset {
	rng := rand.New(rand.NewPCG(c.Seed, c.Seed^0x9e3779b97f4a7c15))
	d := &Dataset{}
	for i := range c.Items {
		d.Items = append(d.Items, fmt.Sprintf("item-%04d", i))
	}
	// Zipf-like popularity, with each item belonging to one taste cluster.
	weight := make([]float64, c.Items)
	byCluster := make([][]int, c.Clusters)
	for i := range c.Items {
		weight[i] = 1 / math.Pow(float64(i+1), 0.9)
		cl := rng.IntN(c.Clusters)
		byCluster[cl] = append(byCluster[cl], i)
	}
	pick := func(pool []int) int {
		var total float64
		for _, i := range pool {
			total += weight[i]
		}
		x := rng.Float64() * total
		for _, i := range pool {
			if x -= weight[i]; x <= 0 {
				return i
			}
		}
		return pool[len(pool)-1]
	}
	all := make([]int, c.Items)
	for i := range all {
		all[i] = i
	}

	const horizon = 1_000_000
	for u := range c.Users {
		d.Users = append(d.Users, fmt.Sprintf("user-%05d", u))
		cluster := rng.IntN(c.Clusters)
		lo, hi := int64(0), int64(horizon)
		if rng.Float64() < c.ColdShare {
			lo = horizon * 9 / 10
		}
		n := 1 + rng.IntN(2*c.EventsPerUser)
		if lo > 0 {
			n = 1 + rng.IntN(3) // late arrivals are few events, all after a typical cut
		}
		for range n {
			item := 0
			if len(byCluster[cluster]) > 0 && rng.Float64() < 0.7 {
				item = pick(byCluster[cluster])
			} else {
				item = pick(all)
			}
			d.Rows = append(d.Rows, Row{User: int32(u), Item: int32(item), TS: lo + rng.Int64N(hi-lo)})
		}
	}
	slices.SortStableFunc(d.Rows, func(a, b Row) int {
		switch {
		case a.TS < b.TS:
			return -1
		case a.TS > b.TS:
			return 1
		}
		return 0
	})
	return d
}
