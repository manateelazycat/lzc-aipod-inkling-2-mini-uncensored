.PHONY: all build test vet package-dev package release clean

all: test build

test:
	go test -v -race ./... -count=1

vet:
	go vet ./...

build:
	mkdir -p dist
	CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -buildvcs=false -trimpath -ldflags '-s -w' -o dist/inkling2-mini-lpk-amd64 ./cmd/controller

package-dev:
	python3 scripts/release.py --stage build_control_bundle
	python3 scripts/release.py --stage package_dev

package:
	python3 scripts/release.py --stage build_lpk

release:
	python3 scripts/release.py

clean:
	rm -rf dist/inkling2-mini-lpk* dist/*.lpk lpk/content-dev
