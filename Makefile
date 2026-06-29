CXX = g++
CXXFLAGS = -std=c++17 -O3 -march=native -ffast-math -funroll-loops -fopenmp -Wall -Wno-unused-variable -Wno-unused-but-set-variable -Wno-unused-function -Wno-stringop-overflow
LDFLAGS = -lm -fopenmp
MAC_CXX ?= clang++
MAC_CXXFLAGS = -std=c++17 -O3 -mcpu=apple-m1 -ffast-math -funroll-loops -DUSE_ACCELERATE -DACCELERATE_NEW_LAPACK -Wall -Wno-unknown-pragmas -Wno-unused-variable -Wno-unused-but-set-variable -Wno-unused-function
MAC_LDFLAGS = -framework Accelerate -lm
CPPLINT ?= cpplint
CPU_ENTRY = src/army.cpp
CPU_DEPS = $(CPU_ENTRY) $(wildcard src/core/* src/model/* src/kernels/* src/data/* src/app/*)
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
HOST_CXX = $(MAC_CXX)
HOST_CXXFLAGS = $(MAC_CXXFLAGS)
HOST_LDFLAGS = $(MAC_LDFLAGS)
else
HOST_CXX = $(CXX)
HOST_CXXFLAGS = $(CXXFLAGS)
HOST_LDFLAGS = $(LDFLAGS)
endif

army: $(CPU_DEPS)
	$(HOST_CXX) $(HOST_CXXFLAGS) $(CPU_ENTRY) -o army $(HOST_LDFLAGS)

army_m1: $(CPU_DEPS)
	$(MAC_CXX) $(MAC_CXXFLAGS) $(CPU_ENTRY) -o army_m1 $(MAC_LDFLAGS)

army_check: $(CPU_DEPS)
	$(HOST_CXX) $(HOST_CXXFLAGS) -DUSE_DOUBLE $(CPU_ENTRY) -o army_check $(HOST_LDFLAGS)

army_m1_check: $(CPU_DEPS)
	$(MAC_CXX) $(MAC_CXXFLAGS) -DUSE_DOUBLE $(CPU_ENTRY) -o army_m1_check $(MAC_LDFLAGS)

check: army_check
	./army_check gradcheck

m1: army_m1

m1-check: army_m1_check
	./army_m1_check gradcheck

lint:
	$(CPPLINT) --recursive src army.cpp

clean:
	rm -f army army_check army_m1 army_m1_check army.bin

.PHONY: clean check m1 m1-check lint
