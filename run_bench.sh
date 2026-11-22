export NUMBA_NUM_THREADS=20

python3 $(pwd)/benchmarks/matmul_numba_bench.py 512 $(pwd)/doc/matmul_numba_bench_512.png
