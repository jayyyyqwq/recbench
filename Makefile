.PHONY: build setup test vet lint fmt

build:
	go build -o bin/recbench ./cmd/recbench

test:
	go test -cover ./...

vet:
	go vet ./...

fmt:
	gofmt -w .
