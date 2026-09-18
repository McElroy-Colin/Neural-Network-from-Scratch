# Usage: 

CC = gcc
NVCC = nvcc

CFLAGS = -I include -Wno-sign-compare
LDFLAGS = -lm
NVCC_FLAGS = -I include -rdc=true

C_RLFLAGS = $(CFLAGS) -O3 -march=native
C_DBGFLAGS = $(CFLAGS) -g -O0 -Wall -Wextra -Wpedantic
CU_DBGFLAGS = $(NVCC_FLAGS) -g -G -O0

#Default to release, override with: make BUILD=debug
BUILD ?= release

C_SRCS = $(wildcard src/*.c) $(wildcard utils/*.c)
CU_SRCS = $(wildcard src/*.cu) $(wildcard utils/*.cu)

TARGET = build/main

C_OBJS = $(C_SRCS:.c=_c.o)
CU_OBJS = $(CU_SRCS:.cu=_cu.o)

ifeq ($(BUILD), debug)
all: debug_hst
	rm -f $(C_OBJS) main_c.o
#all: debug_hst debug_dvc
#	rm -f $(C_OBJS) $(CU_OBJS) main_c.o main_cu.o
else
all: main_hst
	rm -f $(C_OBJS) main_c.o
#all: main_hst main_dvc
#	rm -f $(C_OBJS) $(CU_OBJS) main_c.o main_cu.o
endif

main_hst: main_c.o $(C_OBJS)
	$(CC) $(C_RLFLAGS) $^ -o $(TARGET)_hst.exe $(LDFLAGS)

#main_dvc: main_cu.o $(CU_OBJS) $(C_OBJS)
#	$(NVCC) $(NVCC_FLAGS) $^ -o $(TARGET)_dvc.exe

debug_hst: main_c.o $(C_OBJS)
	$(CC) $(C_DBGFLAGS) $^ -o $(TARGET)_hst_dbg.exe $(LDFLAGS)

#debug_dvc: main_cu.o $(CU_OBJS) $(C_OBJS)
#	$(NVCC) $(CU_DBGFLAG)S $^ -o $(TARGET)_dvc_dbg.exe

ifeq ($(BUILD), debug)
%_c.o: %.c
	$(CC) $(C_DBGFLAGS) -c $< -o $@

%_cu.o: %.cu
	$(NVCC) $(CU_DBGFLAGS) -c $< -o $@
else
%_c.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

%_cu.o: %.cu
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@
endif

clean:
	rm -f $(C_OBJS) $(CU_OBJS) main_c.o main_cu.o

.PHONY: all clean main