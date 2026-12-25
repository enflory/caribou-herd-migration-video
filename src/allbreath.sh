cd "$(dirname "$0")/.."
for b in 0 1 2 3 4; do NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1 nice python3 src/breath.py $b & done; wait; echo breath-done
