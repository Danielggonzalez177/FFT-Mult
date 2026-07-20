from .utils import get_number_to_format
import numpy as np

def bit_reverse_numpy(arr):
    n = len(arr)
    # Calculate the number of bits needed for the largest index
    bit_width = int(np.ceil(np.log2(n))) if n > 1 else 1
    
    # Generate an array of original indices [0, 1, 2, ..., n-1]
    idx = np.arange(n)
    rev_idx = np.zeros(n, dtype=idx.dtype)
    
    # Vectorized bit-reversal loop
    for _ in range(bit_width):
        rev_idx = (rev_idx << 1) | (idx & 1)
        idx >>= 1
        
    # Mask out any indices that exceed the array boundaries (if n is not a power of 2)
    valid_mask = rev_idx < n
    
    # Create the output array
    result = np.empty_like(arr)
    result[rev_idx[valid_mask]] = arr[valid_mask]
    
    return result

def FFT_transform(x):

    N = len(x)
    
    if N == 1:
        return x
    else:
        X_even = FFT_transform(x[::2])
        X_odd = FFT_transform(x[1::2])
        factor = \
          np.exp(-2j*np.pi*np.arange(N)/ N)
        
        X = np.concatenate(\
            [X_even+factor[:int(N/2)]*X_odd,
             X_even+factor[int(N/2):]*X_odd])
        return X
    
def FFT_transform_iter(x):

    N = len(x)
    X = x.astype(complex)

    # Step 1: bit-reversal permutation
    X_rev = bit_reverse_numpy(X)

    length = 2
    W = np.exp(-2j * np.pi * np.arange(N // 2) / N)
    while length <= N:
        half = length // 2
        # twiddle factors for THIS stage — only need half of them
        w = W[::N//length]
        # reshape so each row is one group
        X_rev = X_rev.reshape(-1, length)
        t = w * X_rev[:, half:]
        X_rev[:, half:] = X_rev[:, :half] - t
        X_rev[:, :half] = X_rev[:, :half] + t
        X_rev = X_rev.reshape(N)   # flatten back
        length *= 2

    return X_rev

def inv_FFT_transform_iter(x):

    N = len(x)
    X = x.astype(complex)

    # Step 1: bit-reversal permutation
    X_rev = bit_reverse_numpy(X)

    length = 2
    W = np.exp(2j * np.pi * np.arange(N // 2) / N)
    while length <= N:
        half = length // 2
        # twiddle factors for THIS stage — only need half of them
        w = W[::N//length]
        # reshape so each row is one group
        X_rev = X_rev.reshape(-1, length)
        t = w * X_rev[:, half:]
        X_rev[:, half:] = X_rev[:, :half] - t
        X_rev[:, :half] = X_rev[:, :half] + t
        X_rev = X_rev.reshape(N)   # flatten back
        length *= 2

    return X_rev
def inv_FFT_transform(x):
    N = len(x)
    
    if N == 1:
        return x
    else:
        X_even = inv_FFT_transform(x[::2])
        X_odd = inv_FFT_transform(x[1::2])
        factor = \
          np.exp(2j*np.pi*np.arange(N)/ N)
        
        X = np.concatenate(\
            [X_even+factor[:int(N/2)]*X_odd,
             X_even+factor[int(N/2):]*X_odd])
        return X


def FFT_mult_init(a:float,b:float):
    str_a, decimal_a,sign_a = get_number_to_format(a)
    str_b, decimal_b, sign_b = get_number_to_format(b)
    size_convolution = len(str_a) + len(str_b) - 1
    size_convolution = int(2**(np.ceil(np.log2(size_convolution))))
    array_a = np.array([int(s)for s in str_a],dtype=int)
    array_b = np.array([int(s)for s in str_b],dtype=int)
    array_a_padded = np.pad(array_a,(0, size_convolution -len(array_a) ),mode='constant')
    array_b_padded = np.pad(array_b,(0,size_convolution -len(array_b) ),mode='constant')
    #dft_array_a = np.zeros_like(array_a_padded,dtype="complex")
    #dft_array_b = np.zeros_like(array_b_padded,dtype="complex")

    
    array_a_fft = FFT_transform_iter(array_a_padded)
    array_b_fft = FFT_transform_iter(array_b_padded)


    result_fft = array_a_fft * array_b_fft
    #results_reversed_fft = np.zeros_like(result_fft,dtype="complex")


    results_reversed_fft = inv_FFT_transform_iter(result_fft) * 1/size_convolution


    results_reversed_dft_clean  =  np.round(np.real(results_reversed_fft))
    for i in range(len(results_reversed_dft_clean) - 1, 0, -1):
        results_reversed_dft_clean[i-1] += results_reversed_dft_clean[i] // 10
        results_reversed_dft_clean[i] = results_reversed_dft_clean[i]%10

    result_str = "".join(str(int(d)) for d in results_reversed_dft_clean)


    result_number_nsne = float("0." + result_str)
    final_result = sign_a * sign_b * result_number_nsne * 10**(
    decimal_a + decimal_b - size_convolution -1+ len(result_str)
)

    return final_result


def FFT_mult_np(a:float,b:float):
    str_a, decimal_a,sign_a = get_number_to_format(a)
    str_b, decimal_b, sign_b = get_number_to_format(b)
    size_convolution = len(str_a) + len(str_b) - 1
    size_convolution = int(2**(np.ceil(np.log2(size_convolution))))

    array_a = np.array([int(s)for s in str_a],dtype=int)
    array_b = np.array([int(s)for s in str_b],dtype=int)
    array_a_padded = np.pad(array_a,(0, size_convolution -len(array_a) ),mode='constant')
    array_b_padded = np.pad(array_b,(0,size_convolution -len(array_b) ),mode='constant')
    #dft_array_a = np.zeros_like(array_a_padded,dtype="complex")
    #dft_array_b = np.zeros_like(array_b_padded,dtype="complex")

    
    array_a_fft = FFT_transform_iter(array_a_padded)
    array_b_fft = FFT_transform_iter(array_b_padded)


    result_fft = array_a_fft * array_b_fft
    #results_reversed_fft = np.zeros_like(result_fft,dtype="complex")


    results_reversed_fft = inv_FFT_transform_iter(result_fft) * 1/size_convolution


    results_reversed_dft_clean  =  np.round(np.real(results_reversed_fft))
    
    n = len(results_reversed_dft_clean)
    powers = 10 ** np.arange(n - 1, -1, -1, dtype=object)
    total_value = int(np.sum(results_reversed_dft_clean * powers))


    result_str = str(total_value)
    results_reversed_dft_clean = np.array([int(d) for d in result_str])
    

    result_str = "".join(str(int(d)) for d in results_reversed_dft_clean)


    result_number_nsne = float("0." + result_str)
    final_result = sign_a * sign_b * result_number_nsne * 10**(
    decimal_a + decimal_b - size_convolution -1+ len(result_str)
)

    return final_result



def FFT_mult_base(a: float, b: float):
    str_a, decimal_a, sign_a = get_number_to_format(a)
    str_b, decimal_b, sign_b = get_number_to_format(b)
    size_convolution = len(str_a) + len(str_b) - 1
    size_fft = int(2 ** (np.ceil(np.log2(size_convolution))))

    array_a = np.array([int(s) for s in str_a], dtype=float)
    array_b = np.array([int(s) for s in str_b], dtype=float)
    array_a_padded = np.pad(array_a, (0, size_fft - len(array_a)))
    array_b_padded = np.pad(array_b, (0, size_fft - len(array_b)))

    result_fft = np.fft.ifft(np.fft.fft(array_a_padded) * np.fft.fft(array_b_padded))
    
    
    results_reversed_dft_clean  =  np.round(np.real(result_fft))
    
    n = len(results_reversed_dft_clean)
    powers = 10 ** np.arange(n - 1, -1, -1, dtype=object)
    total_value = int(np.sum(results_reversed_dft_clean * powers))


    result_str = str(total_value)
    results_reversed_dft_clean = np.array([int(d) for d in result_str])
    

    result_str = "".join(str(int(d)) for d in results_reversed_dft_clean)


    result_number_nsne = float("0." + result_str)
    final_result = sign_a * sign_b * result_number_nsne * 10**(
    decimal_a + decimal_b - size_convolution -1+ len(result_str)
)

    return final_result