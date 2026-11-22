package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/jayyyyqwq/recbench/internal/data"
	"github.com/jayyyyqwq/recbench/internal/models"
)

func newServer(t *testing.T) *httptest.Server {
	t.Helper()
	ds := &data.Dataset{
		Users: []string{"ann", "bob"},
		Items: []string{"tea", "mug", "spoon"},
		Rows: []data.Row{
			{User: 0, Item: 0, TS: 1}, {User: 0, Item: 1, TS: 2},
			{User: 1, Item: 0, TS: 3}, {User: 1, Item: 1, TS: 4}, {User: 1, Item: 2, TS: 5},
		},
	}
	m := models.NewItemKNN()
	m.Fit(ds.Rows, len(ds.Items))
	srv := httptest.NewServer(Handler(ds, m))
	t.Cleanup(srv.Close)
	return srv
}

func get(t *testing.T, url string) (*http.Response, response) {
	t.Helper()
	resp, err := http.Get(url)
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var body response
	_ = json.NewDecoder(resp.Body).Decode(&body)
	return resp, body
}

func TestRecommendKnownUser(t *testing.T) {
	srv := newServer(t)
	resp, body := get(t, srv.URL+"/recommend?user=ann&k=1")
	if resp.StatusCode != 200 || !body.Known || len(body.Items) != 1 || body.Items[0] != "spoon" {
		t.Fatalf("unexpected response %d %+v", resp.StatusCode, body)
	}
}

func TestRecommendUnknownUserIsColdStart(t *testing.T) {
	srv := newServer(t)
	resp, body := get(t, srv.URL+"/recommend?user=nobody&k=2")
	if resp.StatusCode != 200 || body.Known || len(body.Items) != 2 {
		t.Fatalf("unexpected response %d %+v", resp.StatusCode, body)
	}
}

func TestRecommendValidatesInput(t *testing.T) {
	srv := newServer(t)
	for _, q := range []string{"", "?user=", "?user=ann&k=0", "?user=ann&k=abc", "?user=ann&k=101"} {
		if resp, _ := get(t, srv.URL+"/recommend"+q); resp.StatusCode != http.StatusBadRequest {
			t.Errorf("query %q: status %d, want 400", q, resp.StatusCode)
		}
	}
}

func TestHealthz(t *testing.T) {
	srv := newServer(t)
	resp, err := http.Get(srv.URL + "/healthz")
	if err != nil || resp.StatusCode != 200 {
		t.Fatalf("healthz failed: %v %v", resp, err)
	}
	resp.Body.Close()
}
