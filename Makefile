CC      = gcc
CFLAGS  = -O3 -std=c11 -Wall -Wextra -fopenmp -Isdk/include
SRC     = $(wildcard sdk/src/*.c)
HDR     = $(wildcard sdk/include/*.h sdk/src/*.h)
PYTHON ?= $(if $(wildcard .venv/Scripts/python.exe),.venv/Scripts/python.exe,python)

build: build/threadwatch.dll

build/threadwatch.dll: $(SRC) $(HDR)
	mkdir -p build
	$(CC) $(CFLAGS) -shared -o $@ $(SRC) -lm
test: build/threadwatch.dll
	$(PYTHON) -m pytest tests/python -q

demo: build
	$(PYTHON) -m uvicorn threadwatch.service.app:app --port 8000

bench: build
	$(PYTHON) experiments/run_matrix.py
clean:
	rm -rf build
.PHONY: build test demo bench clean
