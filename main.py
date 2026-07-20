import os
from dotenv import load_dotenv
from test_run import pair_gen, get_time, plot_all

load_dotenv()

def main():
    MIN_SIZE = int(os.getenv("MIN_SIZE", 1))
    MAX_SIZE = int(os.getenv("MAX_SIZE", 120))

    pairs_list, sizes = pair_gen(MIN_SIZE, MAX_SIZE)
    dft_init_times, dft_np_times, fft_init_times, fft_np_times, fft_base_times = get_time(sizes, pairs_list)
    plot_all(sizes, dft_init_times, dft_np_times, fft_init_times, fft_np_times, fft_base_times)

if __name__ == "__main__":
    main()
