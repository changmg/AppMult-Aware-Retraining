import torch
import math
from tqdm import tqdm

import approx_ops
from apptrain.glob_vars import GLOB_VAR
print_log = GLOB_VAR.LOGGER.info


class GradCalc_DATE25Version():
    """
    DATE'25 version of the gradient calculation for approximate multiplication.
    """
    def __init__(self, lut_maxval, half_ws, lut_appmult_2d):
        super().__init__()
        self.lut_maxvalp1 = lut_maxval + 1
        self.half_ws = half_ws
        self.lut_appmult_2d = lut_appmult_2d

    def obtain_smooth_a(self):
        smooth_a = torch.zeros((self.lut_maxvalp1, self.lut_maxvalp1), dtype=torch.float32)
        # moving average
        for b in range(self.lut_maxvalp1):
            for a in range(self.lut_maxvalp1):
                a_start = max(0, a - self.half_ws)
                a_end = min(self.lut_maxvalp1, a + self.half_ws + 1)
                smooth_a[a, b] = torch.mean(self.lut_appmult_2d[a_start:a_end, b])
        return smooth_a

    def obtain_grad_a_v2(self, smooth_a):
        grad_a = torch.zeros((self.lut_maxvalp1, self.lut_maxvalp1), dtype=torch.float32)
        assert self.half_ws >= 1
        for b in range(self.lut_maxvalp1):
            for a in range(self.lut_maxvalp1):
                if a >= self.half_ws + 1 and a <= self.lut_maxvalp1 - 1 - self.half_ws - 1:
                    grad_a[a, b] = (smooth_a[a+1, b] - smooth_a[a-1, b]) / 2.0
                else:
                    # get max & min value of lut_appmult[:, b]
                    max_val = torch.max(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                    min_val = torch.min(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                    assert max_val >= min_val
                    grad_a[a, b] = (max_val - min_val) / (self.lut_maxvalp1 - 1)
                # grad_a[a, b] = b;
        return grad_a 

    def obtain_smooth_b(self):
        smooth_b = torch.zeros((self.lut_maxvalp1, self.lut_maxvalp1), dtype=torch.float32)
        # moving average
        for a in range(self.lut_maxvalp1):
            for b in range(self.lut_maxvalp1):
                b_start = max(0, b - self.half_ws)
                b_end = min(self.lut_maxvalp1, b + self.half_ws + 1)
                smooth_b[a, b] = torch.mean(self.lut_appmult_2d[a, b_start:b_end])
        return smooth_b

    def obtain_grad_b_v2(self, smooth_b):
        grad_b = torch.zeros((self.lut_maxvalp1, self.lut_maxvalp1), dtype=torch.float32)
        assert self.half_ws >= 1
        for a in range(self.lut_maxvalp1):
            for b in range(self.lut_maxvalp1):
                if b >= self.half_ws + 1 and b <= self.lut_maxvalp1 - 1 - self.half_ws - 1:
                    grad_b[a, b] = (smooth_b[a, b+1] - smooth_b[a, b-1]) / 2.0
                else:
                    # get max & min value of lut_appmult[a, :]
                    max_val = torch.max(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                    min_val = torch.min(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                    assert max_val >= min_val
                    grad_b[a, b] = (max_val - min_val) / (self.lut_maxvalp1 - 1)
                # grad_b[a, b] = a
        return grad_b

    def compute(self):
        print_log('Computing gradients for approximate multiplication...')
        smooth_a = self.obtain_smooth_a()
        smooth_b = self.obtain_smooth_b()
        grad_a = self.obtain_grad_a_v2(smooth_a)
        grad_b = self.obtain_grad_b_v2(smooth_b)
        return grad_a, grad_b

    def convert_to_1d(self, grad_2d, lut_elem_num, lut_col_num, grad_scale_factor):
        assert grad_2d.shape == (self.lut_maxvalp1, self.lut_maxvalp1), f'grad_2d shape {grad_2d.shape} does not match expected shape {(self.lut_maxvalp1, self.lut_maxvalp1)}'
        grad_1d = torch.zeros(lut_elem_num, dtype=torch.int16).cuda()
        for a in range(self.lut_maxvalp1):
            for b in range(self.lut_maxvalp1):
                val = int(torch.round(grad_2d[a, b] / grad_scale_factor))
                assert val >= -2**15 and val < 2**15, f'val={val}, A={a}, B={b}'
                grad_1d[a * lut_col_num + b] = val
        return grad_1d


# class GradCalc_LUT2D():
#     def __init__(self, quantization_bit, num_segments, lut_appmult_2d):
#         super().__init__()
#         self.lut_maxvalp1 = 2**quantization_bit
#         self.num_segments = num_segments
#         self.lut_appmult_2d = lut_appmult_2d

#     def obtain_grad_a(self):
#         grad_a = torch.zeros((self.lut_maxvalp1, self.lut_maxvalp1), dtype=torch.float32)
#         assert self.num_segments >= 1
#         M = self.lut_maxvalp1 - 1
#         for b in range(self.lut_maxvalp1):
#             for seg_idx in range(self.num_segments):
#                 # calculate the left and right boundaries of the segment (float)
#                 left = (seg_idx * M) / self.num_segments
#                 right = ((seg_idx + 1) * M) / self.num_segments
#                 # get the slope of the segment
#                 left_val = self.lut_appmult_2d[round(left), b]
#                 right_val = self.lut_appmult_2d[round(right), b]
#                 assert round(left) < round(right), f'left {round(left)} should be less than right {round(right)}'
#                 grad_val = (right_val - left_val) / (round(right) - round(left))
#                 # fill the gradient for the segment
#                 a_start = math.ceil(left)
#                 a_end = math.ceil(right) - 1 if seg_idx < self.num_segments - 1 else M
#                 assert a_start < a_end, f'a_start {a_start} should be less than a_end {a_end}'
#                 for a in range(a_start, a_end + 1):
#                     grad_a[a, b] = grad_val
#         return grad_a 

#     def obtain_grad_b(self):
#         grad_b = torch.zeros((self.lut_maxvalp1, self.lut_maxvalp1), dtype=torch.float32)
#         assert self.num_segments >= 1
#         M = self.lut_maxvalp1 - 1
#         for a in range(self.lut_maxvalp1):
#             for seg_idx in range(self.num_segments):
#                 # calculate the left and right boundaries of the segment (float)
#                 left = (seg_idx * M) / self.num_segments
#                 right = ((seg_idx + 1) * M) / self.num_segments
#                 # get the slope of the segment
#                 left_val = self.lut_appmult_2d[a, round(left)]
#                 right_val = self.lut_appmult_2d[a, round(right)]
#                 assert round(left) < round(right), f'left {round(left)} should be less than right {round(right)}'
#                 grad_val = (right_val - left_val) / (round(right) - round(left))
#                 # fill the gradient for the segment
#                 b_start = math.ceil(left)
#                 b_end = math.ceil(right) - 1 if seg_idx < self.num_segments - 1 else M
#                 assert b_start < b_end, f'b_start {b_start} should be less than b_end {b_end}'
#                 # print_log(f'a={a}, seg_idx={seg_idx}, left={left}, right={right}, left_val={left_val}, right_val={right_val}, grad_val={grad_val}, b_start={b_start}, b_end={b_end}')
#                 for b in range(b_start, b_end + 1):
#                     grad_b[a, b] = grad_val
#         return grad_b

#     def convert_to_1d(self, grad_2d, lut_elem_num, lut_col_num, grad_scale_factor):
#         assert grad_2d.shape == (self.lut_maxvalp1, self.lut_maxvalp1), f'grad_2d shape {grad_2d.shape} does not match expected shape {(self.lut_maxvalp1, self.lut_maxvalp1)}'
#         grad_1d = torch.zeros(lut_elem_num, dtype=torch.int16).cuda()
#         for a in range(self.lut_maxvalp1):
#             for b in range(self.lut_maxvalp1):
#                 val = int(torch.round(grad_2d[a, b] / grad_scale_factor))
#                 assert val >= -2**15 and val < 2**15, f'val={val}, A={a}, B={b}'
#                 grad_1d[a * lut_col_num + b] = val
#         return grad_1d    


class GradCalc_LUT1D():
    def __init__(self, quantization_bit, lut_appmult_2d, use_signed):
        super().__init__()
        self.lut_elem_num = 2**quantization_bit + 4
        self.lut_maxvalp1 = 2**quantization_bit
        self.lut_appmult_2d = lut_appmult_2d
        self.use_signed = use_signed

    def obtain_grad_a(self):
        grad_a = torch.zeros((self.lut_maxvalp1, ), dtype=torch.float32)
        for b in range(self.lut_maxvalp1):
            if not self.use_signed:
                max_val = torch.max(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                min_val = torch.min(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                grad_a[b] = (max_val - min_val) / (self.lut_maxvalp1 - 1)
            else:
                max_val = torch.max(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                bvalue_for_max = torch.argmax(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                min_val = torch.min(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                bvalue_for_min = torch.argmin(self.lut_appmult_2d[0:self.lut_maxvalp1, b])
                if bvalue_for_min < bvalue_for_max:
                    grad_a[b] = (max_val - min_val) / (self.lut_maxvalp1 - 1)
                else:
                    grad_a[b] = -(max_val - min_val) / (self.lut_maxvalp1 - 1)
        return grad_a 

    def obtain_grad_b(self):
        grad_b = torch.zeros((self.lut_maxvalp1, ), dtype=torch.float32)
        for a in range(self.lut_maxvalp1):
            if not self.use_signed:
                max_val = torch.max(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                min_val = torch.min(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                grad_b[a] = (max_val - min_val) / (self.lut_maxvalp1 - 1)
            else:
                max_val = torch.max(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                aval_for_max = torch.argmax(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                min_val = torch.min(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                aval_for_min = torch.argmin(self.lut_appmult_2d[a, 0:self.lut_maxvalp1])
                if aval_for_min < aval_for_max:
                    grad_b[a] = (max_val - min_val) / (self.lut_maxvalp1 - 1)
                else:
                    grad_b[a] = -(max_val - min_val) / (self.lut_maxvalp1 - 1)
        return grad_b

    def adjust_to_int(self, grad_fp, grad_scale_factor):
        grad_int = torch.zeros(self.lut_elem_num, dtype=torch.int16).cuda()
        for i in range(self.lut_maxvalp1):
            val = int(torch.round(grad_fp[i] / grad_scale_factor))
            assert val >= -2**15 and val < 2**15, f'val={val}, i={i}'
            grad_int[i] = val
        return grad_int
 

class GradCalc_ConstScale():
    def __init__(self, lut_appmult_2d):
        super().__init__()
        self.lut_appmult_2d = lut_appmult_2d

    def obtain_const_scale(self):
        a_size, b_size= self.lut_appmult_2d.shape
        sum_ypy, sum_yp2 = 0.0, 0.0
        for a in range(a_size):
            for b in range(b_size):
                sum_ypy += (a * b) * self.lut_appmult_2d[a, b]
                sum_yp2 += self.lut_appmult_2d[a, b]**2
        return sum_ypy / sum_yp2


class AppMultLookupTables:
    """
    Class to hold the lookup tables for approximate multiplication and its gradients.
    The lookup tables are initialized from a file.
    """

    def __init__(self, file_name: str, quantization_bit: int, use_signed: bool, grad_choice: str, half_window_size: int = 32):
        """
        Initialize the lookup tables from a file.
        :param file_name: The name of the file containing the lookup tables.
        :param quantization_bit: The bitwidth for quantization (e.g., 4, 6, 7, or 8).
        :param use_signed: Whether to use signed quantization.
        :param grad_choice: The choice of gradient calculation method ('ste', 'grad2d', 'grad1d', or 'const_scale').
        :param half_window_size: The half window size for the difference-based gradient, only used when grad_choice is 'grad2d'.
        """
        # lookup table shape parameters
        # must match the CUDA code settings, do not touch!!!!!!!!
        # padding to mitigate bank conflict
        self.quantization_bit = quantization_bit
        self.use_signed = use_signed
        self.grad_choice = grad_choice
        self.LUT_MAXVAL = 2**quantization_bit - 1
        LUT_ROW_NUM = self.LUT_MAXVAL + 2
        self.LUT2D_COL_NUM = self.LUT_MAXVAL + 3                     
        if quantization_bit == 4:
            self.LUT2D_ELEM_NUM = LUT_ROW_NUM * self.LUT2D_COL_NUM + 718
        elif quantization_bit == 6:
            self.LUT2D_ELEM_NUM = LUT_ROW_NUM * self.LUT2D_COL_NUM + 830
        elif quantization_bit == 7:
            self.LUT2D_ELEM_NUM = LUT_ROW_NUM * self.LUT2D_COL_NUM + 638
        elif quantization_bit == 8:
            self.LUT2D_ELEM_NUM = LUT_ROW_NUM * self.LUT2D_COL_NUM + 254
        else:
            raise NotImplementedError(f'quantization_bit = {quantization_bit} is not supported')
        # initialize lut
        self.lut_appmult, self.lut_appmult_2d = self.parse_lut(file_name, use_signed)
        assert self.lut_appmult is not None, 'lut_appmult is not initialized'
        assert self.lut_appmult_2d is not None, 'lut_appmult_2d is not initialized'
        # initialize gradient parameters
        self.lut_grad_a = None            # lookup table for the gradient of the approximate multiplication w.r.t. the first operand
        self.lut_grad_b = None            # lookup table for the gradient of the approximate multiplication w.r.t. the second operand
        self.grad_scale_factor = None     # scale factor for the gradients
        self.const_grad_scale_inv = None  # constant scale factor for the gradients (only used for GradCalc_ConstScale)
        # initialize gradient LUTs
        if grad_choice == 'grad2d':
            self.init_2d_grad_luts(half_window_size=half_window_size)
            # self.init_2d_grad_luts(num_segments=half_window_size)
        elif grad_choice == 'grad1d':
            self.init_1d_grad_luts()
        elif grad_choice == 'const_scale':
            self.init_const_grad_scale()
        elif grad_choice == 'ste':
            print_log('Using STE gradient for AppMult')
        else:
            raise ValueError(f'Unknown gradient choice: {grad_choice}')
        # fix lut for 8-bit quantization
        self.fix_lut_for_8bit()

    def fix_lut_for_8bit(self):
        """
        Fix the lookup table for 8-bit quantization.
        This is to ensure that the lookup table is compatible with the CUDA kernel.
        """
        if self.quantization_bit == 8:
            print_log('Fixing lookup table for 8-bit quantization...')
            if not self.use_signed:
                # for unsigned quantization
                # set lut[255, :] = 0, lut[:, 255] = 0
                # these values are reserved for out of range values in the CUDA kernel
                # during the multiplication, if one operand is 255, it means out of range
                out_of_range_idx = 2**(self.quantization_bit) - 1
            else:
                # for signed quantization
                # set lut[0, :] = 0, lut[:, 0] = 0
                # after shifting the values with 2^7, lut_signed[-128, :] = 0, lut_signed[:, -128] = 0
                # these values are reserved for out of range values in the CUDA kernel
                # moreover, the range is [-127, 127] for signed quantization
                # so we can safely use -128 as the out of range
                out_of_range_idx = 0
                
            # the quantization range is [0, 254] for 8-bit quantization
            for i in range(self.LUT_MAXVAL + 1):
                self.lut_appmult[i * self.LUT2D_COL_NUM + out_of_range_idx] = 0
                self.lut_appmult[out_of_range_idx * self.LUT2D_COL_NUM + i] = 0
            if self.grad_choice == 'grad2d':
                for i in range(self.LUT_MAXVAL + 1):
                    self.lut_grad_a[i * self.LUT2D_COL_NUM + out_of_range_idx] = 0
                    self.lut_grad_a[out_of_range_idx * self.LUT2D_COL_NUM + i] = 0
                    self.lut_grad_b[i * self.LUT2D_COL_NUM + out_of_range_idx] = 0
                    self.lut_grad_b[out_of_range_idx * self.LUT2D_COL_NUM + i] = 0
            elif self.grad_choice == 'grad1d':
                self.lut_grad_a[out_of_range_idx] = 0
                self.lut_grad_b[out_of_range_idx] = 0
            print_log(f'lut_grad_a: {self.lut_grad_a}')
            print_log(f'lut_grad_b: {self.lut_grad_b}')

    def init_2d_grad_luts(self, half_window_size: int):
        assert not self.use_signed, f'2D gradient calculation is not supported for signed quantization, but got use_signed={self.use_signed}'
        grad_calc = GradCalc_DATE25Version(lut_maxval=self.LUT_MAXVAL, half_ws=half_window_size, lut_appmult_2d=self.lut_appmult_2d)
        grad_a_2d, grad_b_2d = grad_calc.compute()
        # calculate the scale factor for the gradients
        max_grad_abs_val = max(torch.max(torch.abs(grad_a_2d)), torch.max(torch.abs(grad_b_2d)))
        assert max_grad_abs_val > 0, f'max_grad_abs_val = {max_grad_abs_val} should be greater than 0'
        num_storing_bits = 16
        self.grad_scale_factor = max_grad_abs_val / (2**(num_storing_bits - 1) - 1)
        for i in range(2):
            print_log(f'grad_a_2d[{i}, :]: {grad_a_2d[i, :]}')
        for i in range(2):
            print_log(f'grad_b_2d[:, {i}]: {grad_b_2d[:, i]}')
        print_log(f'GRAD_SCALE_FACTOR = {self.grad_scale_factor}')
        # convert to 1D
        self.lut_grad_a = grad_calc.convert_to_1d(grad_2d=grad_a_2d, lut_elem_num=self.LUT2D_ELEM_NUM, lut_col_num=self.LUT2D_COL_NUM, grad_scale_factor=self.grad_scale_factor)
        self.lut_grad_b = grad_calc.convert_to_1d(grad_2d=grad_b_2d, lut_elem_num=self.LUT2D_ELEM_NUM, lut_col_num=self.LUT2D_COL_NUM, grad_scale_factor=self.grad_scale_factor)

    def init_1d_grad_luts(self):
        grad_calc = GradCalc_LUT1D(quantization_bit=self.quantization_bit, lut_appmult_2d=self.lut_appmult_2d, use_signed=self.use_signed)
        grad_a_fp = grad_calc.obtain_grad_a()
        grad_b_fp = grad_calc.obtain_grad_b()
        max_grad_abs_val = max(torch.max(torch.abs(grad_a_fp)), torch.max(torch.abs(grad_b_fp)))
        assert max_grad_abs_val > 0, f'max_grad_abs_val = {max_grad_abs_val} should be greater than 0'
        num_storing_bits = 16
        self.grad_scale_factor = max_grad_abs_val / (2**(num_storing_bits - 1) - 1)
        print_log(f'grad_a_fp: {grad_a_fp}')
        print_log(f'grad_b_fp: {grad_b_fp}')
        print_log(f'GRAD_SCALE_FACTOR = {self.grad_scale_factor}')
        self.lut_grad_a = grad_calc.adjust_to_int(grad_fp=grad_a_fp, grad_scale_factor=self.grad_scale_factor)
        self.lut_grad_b = grad_calc.adjust_to_int(grad_fp=grad_b_fp, grad_scale_factor=self.grad_scale_factor)

    def init_const_grad_scale(self):
        grad_calc = GradCalc_ConstScale(lut_appmult_2d=self.lut_appmult_2d)
        const_grad_scale = grad_calc.obtain_const_scale()
        print_log(f'const_grad_scale = {const_grad_scale}')
        self.const_grad_scale_inv = 1.0 / const_grad_scale

    def parse_lut(self, file_name: str, use_signed: bool):
        print_log(f'Initializing lookup tables from {file_name}...')
        state = 'init'
        lut_appmult = torch.zeros(self.LUT2D_ELEM_NUM, dtype=torch.uint16).cuda() if not use_signed else torch.zeros(self.LUT2D_ELEM_NUM, dtype=torch.int16).cuda()
        lut_appmult_2d = torch.zeros((self.LUT_MAXVAL + 1, self.LUT_MAXVAL + 1), dtype=torch.float32)
        num_entries = 0
        with open(file_name, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith('LUT for approximate multiplier:'):
                    state = 'load_appmult'
                    continue
                elif line.startswith('LUT for the gradient of the approximate multiplier w.r.t. the first operand:'):
                    state = 'load_grad_a'
                    continue
                elif line.startswith('LUT for the gradient of the approximate multiplier w.r.t. the second operand:'):
                    state = 'load_grad_b'
                    continue
                elif state == 'init': # skip header
                    continue
                # parse lines; in each line, the first element is operand a, the second element is operand b, and the third element is the result
                a, b, res = line.split()
                a, b, res = int(a), int(b), int(res)
                if a < 0 or b < 0 or res < 0:
                    assert use_signed, f'Negative values found in the lookup table: a={a}, b={b}, res={res}. Signed/Symmetric quantization should be used.'
                a_idx = a if not use_signed else a + 2**(self.quantization_bit - 1)
                b_idx = b if not use_signed else b + 2**(self.quantization_bit - 1)
                if state == 'load_appmult':
                    # print_log(f'Loading appmult: a={a}, b={b}, a_idx={a_idx}, b_idx={b_idx}, res={res}')
                    lut_appmult[a_idx * self.LUT2D_COL_NUM + b_idx] = res
                    lut_appmult_2d[a_idx, b_idx] = res
                    num_entries += 1
                elif state != 'load_grad_a' and state != 'load_grad_b':
                    raise ValueError('Unknown state')
        assert num_entries == (self.LUT_MAXVAL + 1)**2, f'Number of entries in the lookup table {num_entries} does not match expected value {(self.LUT_MAXVAL + 1)**2}'
        return lut_appmult, lut_appmult_2d
