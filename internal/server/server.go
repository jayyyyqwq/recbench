// Package server exposes a fitted recommender over HTTP.
package server

import (
	"encoding/json"
	"net/http"
	"strconv"

	"github.com/jayyyyqwq/recbench/internal/data"
	"github.com/jayyyyqwq/recbench/internal/models"
)

const (
	defaultK = 10
	maxK     = 100
)

type response struct {
	User  string   `json:"user"`
	Known bool     `json:"known"` // false means a cold-start user, served popularity
	Items []string `json:"items"`
}

// Handler serves GET /recommend?user=ID&k=N and GET /healthz.
func Handler(ds *data.Dataset, m *models.ItemKNN) http.Handler {
	index := make(map[string]int32, len(ds.Users))
	for i, u := range ds.Users {
		index[u] = int32(i)
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("ok"))
	})
	mux.HandleFunc("GET /recommend", func(w http.ResponseWriter, r *http.Request) {
		user := r.URL.Query().Get("user")
		if user == "" {
			http.Error(w, "missing user", http.StatusBadRequest)
			return
		}
		k := defaultK
		if s := r.URL.Query().Get("k"); s != "" {
			n, err := strconv.Atoi(s)
			if err != nil || n < 1 || n > maxK {
				http.Error(w, "k must be between 1 and "+strconv.Itoa(maxK), http.StatusBadRequest)
				return
			}
			k = n
		}

		id, known := index[user]
		if !known {
			id = -1 // no history, so the model falls back to popularity
		}
		items := make([]string, 0, k)
		for _, it := range m.Recommend(id, k) {
			items = append(items, ds.Items[it])
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(response{User: user, Known: known && m.Known(id), Items: items})
	})
	return mux
}
