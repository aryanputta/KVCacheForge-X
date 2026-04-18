# Benchmarks

Generated benchmark artifacts go to `reports/generated/`.

Use:

- `python3 -m kvcacheforge_x.cli benchmark ...`
- `python3 -m kvcacheforge_x.cli tune ...`

Track at minimum:

- TTFT
- TPOT
- p50 / p95 / p99 latency
- throughput
- cache hit rate
- eviction rate
- fragmentation
- HBM stalls
- GPU busy
- tokens per watt
- users per GPU

