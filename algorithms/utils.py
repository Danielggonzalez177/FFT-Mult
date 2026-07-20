import numpy as np
import scipy as sp
from decimal import Decimal




def get_number_to_format(x):
    sign = 1
    if x < 0:
        sign = -1
    x *= sign 
    str_x = f"{x:.32e}"
    i = str_x.index("e")
    decimal = int(str_x[i+1:]) +1
    index_initial_decimal = str_x.index(".")
    list_str_x = list(str_x)
    list_str_x.pop(index_initial_decimal)
    exact_str_x = "".join(list_str_x)[:i-1].rstrip("0")
    return exact_str_x,decimal,sign