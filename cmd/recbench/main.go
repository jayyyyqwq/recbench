// Command recbench evaluates recommenders the honest way: split by time,
// compare against popularity, and report coverage, cold start and uncertainty.
package main

import (
	"errors"
	"flag"
	"fmt"
	"net/http"
	"os"
	"time"

	"github.com/jayyyyqwq/recbench/internal/data"
	"github.com/jayyyyqwq/recbench/internal/metrics"
	"github.com/jayyyyqwq/recbench/internal/models"
	"github.com/jayyyyqwq/recbench/internal/server"
)

const usage = `usage:
  recbench demo                           generate data, evaluate, print the report
  recbench gen   [flags] -out data.csv    write a synthetic interaction log
  recbench eval  [flags] data.csv         evaluate on your log (user,item,ts)
  recbench serve [flags] data.csv         serve recommendations over HTTP
`

func main() {
	if len(os.Args) < 2 {
		fmt.Fprint(os.Stderr, usage)
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "demo":
		err = runDemo()
	case "gen":
		err = runGen(os.Args[2:])
	case "eval":
		err = runEval(os.Args[2:])
	case "serve":
		err = runServe(os.Args[2:])
	case "-h", "--help", "help":
		fmt.Print(usage)
	default:
		fmt.Fprint(os.Stderr, usage)
		err = fmt.Errorf("unknown command %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "recbench:", err)
		os.Exit(1)
	}
}

func genFlags(fs *flag.FlagSet) *data.GenConfig {
	c := &data.GenConfig{}
	fs.IntVar(&c.Users, "users", 3000, "number of users")
	fs.IntVar(&c.Items, "items", 600, "number of items")
	fs.IntVar(&c.Clusters, "clusters", 8, "number of taste clusters")
	fs.IntVar(&c.EventsPerUser, "events", 14, "mean events per user")
	fs.Float64Var(&c.ColdShare, "cold", 0.3, "share of users who only appear in the last 10% of time")
	fs.Uint64Var(&c.Seed, "seed", 7, "random seed")
	return c
}

func runDemo() error {
	cfg := data.GenConfig{Users: 3000, Items: 600, Clusters: 8, EventsPerUser: 14, ColdShare: 0.3, Seed: 7}
	fmt.Printf("synthetic log: %d users, %d items, 30%% of users arrive late\n\n", cfg.Users, cfg.Items)
	return evaluate(data.Generate(cfg), 0.8, 10, 1000)
}

func runGen(args []string) error {
	fs := flag.NewFlagSet("gen", flag.ContinueOnError)
	cfg := genFlags(fs)
	out := fs.String("out", "", "output csv path (required)")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *out == "" {
		return errors.New("-out is required")
	}
	if err := cfg.Validate(); err != nil {
		return err
	}
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	if err := data.Generate(*cfg).WriteCSV(f); err != nil {
		f.Close()
		return err
	}
	fmt.Println("wrote", *out)
	return f.Close()
}

func runEval(args []string) error {
	fs := flag.NewFlagSet("eval", flag.ContinueOnError)
	split := fs.Float64("split", 0.8, "share of the timeline used for training")
	k := fs.Int("k", 10, "list length")
	boot := fs.Int("bootstrap", 1000, "bootstrap resamples for the confidence interval")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *split <= 0 || *split >= 1 || *k < 1 {
		return errors.New("usage: recbench eval [-split 0.8] [-k 10] [-bootstrap 1000] data.csv")
	}
	ds, err := load(fs.Arg(0))
	if err != nil {
		return err
	}
	return evaluate(ds, *split, *k, *boot)
}

func runServe(args []string) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	addr := fs.String("addr", "127.0.0.1:8080", "listen address")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("usage: recbench serve [-addr 127.0.0.1:8080] data.csv")
	}
	ds, err := load(fs.Arg(0))
	if err != nil {
		return err
	}
	m := models.NewItemKNN()
	m.Fit(ds.Rows, len(ds.Items))
	fmt.Printf("serving %d users on http://%s/recommend?user=ID&k=10\n", len(ds.Users), *addr)
	srv := &http.Server{
		Addr:              *addr,
		Handler:           server.Handler(ds, m),
		ReadHeaderTimeout: 5 * time.Second,
		ReadTimeout:       10 * time.Second,
		WriteTimeout:      10 * time.Second,
		IdleTimeout:       60 * time.Second,
		MaxHeaderBytes:    16 << 10,
	}
	return srv.ListenAndServe()
}

func load(path string) (*data.Dataset, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return data.ReadCSV(f)
}

func evaluate(ds *data.Dataset, split float64, k, boot int) error {
	train, test, _ := ds.SplitAt(split)
	if len(train) == 0 || len(test) == 0 {
		return errors.New("split left train or test empty")
	}

	rep := metrics.Evaluate(train, test, len(ds.Items), k, []models.Model{
		models.NewRandom(1), &models.Popularity{}, models.NewItemKNN(),
	})

	if rep.EvalUsers == 0 {
		return errors.New("no user has a new item in the test period; try a smaller -split")
	}
	fmt.Printf("train %d rows, test %d rows, %d evaluated users (%d cold-start, %.0f%%), catalogue %d\n\n",
		len(train), len(test), rep.EvalUsers, rep.ColdUsers, 100*float64(rep.ColdUsers)/float64(rep.EvalUsers), rep.Catalogue)
	fmt.Printf("%-12s %9s %9s %9s %9s %10s\n", "model", fmt.Sprintf("Hit@%d", k), "warm", "cold", fmt.Sprintf("NDCG@%d", k), "coverage")
	for _, m := range rep.Models {
		fmt.Printf("%-12s %9.4f %9.4f %9.4f %9.4f %9.1f%%\n", m.Name, m.HitRate, m.HitRateWarm, m.HitRateCold, m.NDCG, 100*m.Coverage)
	}

	pop, knn := rep.Models[1], rep.Models[2]
	mean, lo, hi := metrics.BootstrapDiff(knn.Hits, pop.Hits, boot, 42)
	fmt.Printf("\n%s minus %s, Hit@%d: %+.4f  (95%% CI %+.4f to %+.4f)\n", knn.Name, pop.Name, k, mean, lo, hi)
	switch {
	case lo > 0:
		fmt.Println("the gain over popularity is distinguishable from noise")
	case hi < 0:
		fmt.Println("the model is worse than popularity")
	default:
		fmt.Println("the interval contains 0: no evidence the model beats popularity")
	}
	if pop.Coverage > 0 {
		fmt.Printf("coverage: %.1fx the catalogue share popularity reaches\n", knn.Coverage/pop.Coverage)
	}
	return nil
}
