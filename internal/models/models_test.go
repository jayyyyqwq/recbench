package models

import (
	"slices"
	"testing"

	"github.com/jayyyyqwq/recbench/internal/data"
)

// Items 0 and 1 are bought together by users 0-2; item 2 is popular on its own.
var rows = []data.Row{
	{User: 0, Item: 0, TS: 1}, {User: 0, Item: 1, TS: 2},
	{User: 1, Item: 0, TS: 3}, {User: 1, Item: 1, TS: 4},
	{User: 2, Item: 0, TS: 5},
	{User: 3, Item: 2, TS: 6}, {User: 4, Item: 2, TS: 7}, {User: 5, Item: 2, TS: 8}, {User: 6, Item: 2, TS: 9},
}

func TestPopularityRanksByDistinctUsersAndSkipsSeen(t *testing.T) {
	var p Popularity
	p.Fit(rows, 3)
	if got := p.Recommend(99, 3); !slices.Equal(got, []int32{2, 0, 1}) {
		t.Fatalf("got %v, want [2 0 1]", got)
	}
	if got := p.Recommend(3, 3); slices.Contains(got, 2) {
		t.Fatalf("item 2 was already seen by user 3: %v", got)
	}
}

func TestItemKNNUsesCoOccurrence(t *testing.T) {
	m := NewItemKNN()
	m.Fit(rows, 3)
	// User 2 bought item 0; item 1 is its co-purchased neighbour and must
	// come before the globally popular item 2.
	if got := m.Recommend(2, 1); !slices.Equal(got, []int32{1}) {
		t.Fatalf("got %v, want [1]", got)
	}
	if !m.Known(2) || m.Known(99) {
		t.Fatal("Known should reflect training history")
	}
}

func TestItemKNNColdUserFallsBackToPopularity(t *testing.T) {
	m := NewItemKNN()
	m.Fit(rows, 3)
	if got := m.Recommend(99, 1); !slices.Equal(got, []int32{2}) {
		t.Fatalf("got %v, want [2]", got)
	}
}

func TestItemKNNFillsFromPopularityWhenNeighbourhoodIsSmall(t *testing.T) {
	m := NewItemKNN()
	m.Fit(rows, 3)
	got := m.Recommend(2, 2)
	if len(got) != 2 || slices.Contains(got, 0) {
		t.Fatalf("want 2 unseen items, got %v", got)
	}
}

func TestRandomIsDeterministicPerUser(t *testing.T) {
	r := NewRandom(5)
	r.Fit(rows, 3)
	a, b := r.Recommend(1, 2), r.Recommend(1, 2)
	if !slices.Equal(a, b) {
		t.Fatal("same user must get the same list")
	}
	if slices.Contains(a, 0) || slices.Contains(a, 1) {
		t.Fatalf("seen items leaked into %v", a)
	}
}
