from .utils import get_number_to_format
import numpy as np

def DFT_mult_init(a:float,b:float):
    str_a, decimal_a,sign_a = get_number_to_format(a)
    str_b, decimal_b, sign_b = get_number_to_format(b)
    size_convolution = len(str_a) + len(str_b) - 1
    array_a = np.array([int(s)for s in str_a],dtype=int)
    array_b = np.array([int(s)for s in str_b],dtype=int)
    array_a_padded = np.pad(array_a,(0, size_convolution -len(array_a) ),mode='constant')
    array_b_padded = np.pad(array_b,(0,size_convolution -len(array_b) ),mode='constant')
    dft_array_a = np.zeros_like(array_a_padded,dtype="complex")
    dft_array_b = np.zeros_like(array_b_padded,dtype="complex")
    
    for k in range(0,size_convolution):
        base_value = np.exp( -  1j *  2 * np.pi * k /size_convolution)
        exponents = np.arange(size_convolution)
        dft_array_a[k] = np.sum(array_a_padded * np.power(base_value, exponents) )
        dft_array_b[k] = np.sum(array_b_padded * np.power(base_value, exponents) )

    result_dft = dft_array_a * dft_array_b
    results_reversed_dft = np.zeros_like(result_dft,dtype="complex")


    for k in range(0,size_convolution):
        base_value = np.exp( 1j *  2 * np.pi * k /size_convolution)
        exponents = np.arange(size_convolution)
        results_reversed_dft[k] = (1/size_convolution) * np.sum(result_dft * np.power(base_value, exponents) )


    results_reversed_dft_clean  =  np.round(np.real(results_reversed_dft))
    for i in range(len(results_reversed_dft_clean) - 1, 0, -1):
        results_reversed_dft_clean[i-1] += results_reversed_dft_clean[i] // 10
        results_reversed_dft_clean[i] = results_reversed_dft_clean[i]%10


    result_str = "".join(str(int(d)) for d in results_reversed_dft_clean)


    result_number_nsne = float("0." + result_str)
    final_result = sign_a * sign_b * result_number_nsne * 10**(
    decimal_a + decimal_b - len(str_a) - len(str_b) + len(result_str)
)

    return final_result



def DFT_mult_np(a:float,b:float):
    str_a, decimal_a,sign_a = get_number_to_format(a)
    str_b, decimal_b, sign_b = get_number_to_format(b)
    size_convolution = len(str_a) + len(str_b) - 1
    array_a = np.array([int(s)for s in str_a],dtype=int)
    array_b = np.array([int(s)for s in str_b],dtype=int)
    array_a_padded = np.pad(array_a,(0, size_convolution -len(array_a) ),mode='constant')
    array_b_padded = np.pad(array_b,(0,size_convolution -len(array_b) ),mode='constant')
    dft_array_a = np.zeros_like(array_a_padded,dtype="complex")
    dft_array_b = np.zeros_like(array_b_padded,dtype="complex")
    

    i, j = np.meshgrid(np.arange(size_convolution), np.arange(size_convolution))
    omega = np.exp(-2j * np.pi * i * j / size_convolution)
    dft_array_a = np.dot(omega, array_a_padded)
    dft_array_b = np.dot(omega, array_b_padded)


    result_dft = dft_array_a * dft_array_b
    results_reversed_dft = np.zeros_like(result_dft,dtype="complex")

    inv_omega = np.exp(2j * np.pi * i * j / size_convolution)
    results_reversed_dft = (1/size_convolution) *  np.dot(inv_omega,result_dft)

    results_reversed_dft_clean = np.round(np.real(results_reversed_dft))


    n = len(results_reversed_dft_clean)
    powers = 10 ** np.arange(n - 1, -1, -1, dtype=object)
    total_value = int(np.sum(results_reversed_dft_clean * powers))


    result_str = str(total_value)
    results_reversed_dft_clean = np.array([int(d) for d in result_str])




    result_str = "".join(str(int(d)) for d in results_reversed_dft_clean)


    result_number_nsne = float("0." + result_str)
    final_result = sign_a * sign_b * result_number_nsne * 10**(
    decimal_a + decimal_b - len(str_a) - len(str_b) + len(result_str)
)

    return final_result

