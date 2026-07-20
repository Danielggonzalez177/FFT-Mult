import algorithms
import numpy as np
import time
import matplotlib.pyplot as plt
from random import randint



def pair_gen(MIN_SIZE, MAX_SIZE):
    pairs_list = []
    sizes = []
    for n in range(MIN_SIZE, MAX_SIZE):
        a = randint(10**(n - 1), (10**n) - 1) + 1
        b = randint(10**(n - 1), (10**n) - 1) + 1
        pairs_list.append([a, b])
        sizes.append(max(len(str(a)), len(str(b))))
    return pairs_list, np.array(sizes)


def get_time(sizes,pairs):
    dft_init_times = np.zeros(len(sizes))
    dft_np_times =  np.zeros(len(sizes))
    fft_init_times =  np.zeros(len(sizes))
    fft_np_times =  np.zeros(len(sizes))
    fft_base_times =  np.zeros(len(sizes))

    for i in range(len(pairs)):

        start_time = time.perf_counter()
        result = algorithms.DFT_mult_init(pairs[i][0],pairs[i][1])
        end_time = time.perf_counter()

        dft_init_times[i] = end_time - start_time


        start_time = time.perf_counter()
        result = algorithms.DFT_mult_np(pairs[i][0],pairs[i][1])
        end_time = time.perf_counter()

        dft_np_times[i] = end_time - start_time

        start_time = time.perf_counter()
        result = algorithms.FFT_mult_init(pairs[i][0],pairs[i][1])
        end_time = time.perf_counter()

        fft_init_times[i] = end_time - start_time

        start_time = time.perf_counter()
        result = algorithms.FFT_mult_np(pairs[i][0],pairs[i][1])
        end_time = time.perf_counter()

        fft_np_times[i] = end_time - start_time

        start_time = time.perf_counter()
        result = algorithms.FFT_mult_base(pairs[i][0],pairs[i][1])
        end_time = time.perf_counter()

        fft_base_times[i] = end_time - start_time

    return dft_init_times, dft_np_times, fft_init_times, fft_np_times, fft_base_times

def _fit_reference(curve, data):

    data = np.asarray(data, dtype=float)
    c = np.exp(np.mean(np.log(data) - np.log(curve)))
    return c * curve

def plot_all(sizes,dft_init_times, dft_np_times, fft_init_times, fft_np_times, fft_base_times):

    n_squared = sizes**2
    nlogn = sizes * np.log(sizes+ 0.1)

    _, ax = plt.subplots(figsize=(8, 6))

    ax.loglog(sizes, dft_init_times, 'o-', label='DFT (Iterative)')
    ax.loglog(sizes, dft_np_times,  's-', label='DFT (numpy)')
 
    
    ax.loglog(sizes, fft_init_times, '^-', label='FFT (Iterative)')
    ax.loglog(sizes, fft_np_times,  'd-', label='FFT (numpy)')
    ax.loglog(sizes, fft_base_times,  '*-', label='FFT (Base)')
 
    
    ax.loglog(sizes, _fit_reference(n_squared, dft_init_times),
              '--', color='0.5', label=r'$O(n^2)$')
    ax.loglog(sizes, _fit_reference(nlogn, fft_init_times),
              ':', color='0.5', label=r'$O(n\log n)$')
 
    ax.set_xlabel('Input size $n$')
    ax.set_ylabel('Time (s)')
    ax.set_title('DFT vs. FFT runtime and theoretical complexity')
    ax.grid(True, which='both', ls=':', alpha=0.4)
    ax.legend()
    plt.show()
    return ax


    