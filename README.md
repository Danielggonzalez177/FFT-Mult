# FFT Multiplication — Complexity Benchmark

An experiment to observe empirical evidence of the O(n²) vs O(n log n) complexity gap between DFT and FFT when used for large-integer multiplication via polynomial convolution.

## Idea

Multiplying two numbers digit-by-digit is equivalent to computing a polynomial convolution. The naive DFT computes this in O(n²), while the Fast Fourier Transform reduces it to O(n log n). This project implements both from scratch and benchmarks them against the digit count of the inputs, making the complexity difference visible in a runtime plot.

## Implementations

| Function | Algorithm | Complexity |
|---|---|---|
| `DFT_mult_init` | Explicit DFT loop | O(n²) |
| `DFT_mult_np` | Vectorized DFT matrix (numpy) | O(n²) |
| `FFT_mult_init` | Iterative Cooley-Tukey loop | O(n log n) |
| `FFT_mult_np` | Numpy Cooley-Tukey | O(n log n) |
| `FFT_mult_base` | NumPy FFT (reference baseline) | O(n log n) |

## Project Structure

```
algorithms/
├── utils.py      # number-to-digit-string formatting
├── dft.py        # DFT implementations
└── fft.py        # FFT implementations (recursive, iterative, numpy baseline)
test_run.py       # input generation, timing, and plotting
main.py           # entry point
```

## Running

```bash
uv sync
uv run python main.py
```

Set `MAX_SIZE` in `.env` to control how many digit-size steps are benchmarked (default: 120).
