#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cassert>
#include <iostream>
#include <torch/extension.h>
#include <torch/serialize/tensor.h>

#include "utils.h"
#include "appmult_configs.h"


/**
 * Compute the forward pass of the approximate gemm operation
 * 
 * In this kernel, there are CEIL_DIV(N, BLOCK_SIZE_N) * CEIL_DIV(M, BLOCK_SIZE_M) thread blocks
 * Each block computes a sub-matrix of C, which has a size of BLOCK_SIZE_M x BLOCK_SIZE_N
 * C_BMxBN = matmul(A_BMxK, B_KxBN) = \sum_{k=0}^{K/BK-1} matmul(A_BMxBK_k, B_BKxBN_k)
 * 
 * @param A: input, input matrix A, shape (M, K), int8, row-major
 * @param B: input, input matrix B, shape (K, N), int8, row-major
 * @param C: output, output matrix C, shape (M, N), int32, row-major
 * @param lut: input, lookup table for approximate multiplication
 * @param M: input, row number of A
 * @param K: input, col number of A and row number of B
 * @param N: input, col number of B
 * 
 * Template parameters:
 * BLOCK_SIZE_M: height of block of C that each thread block calculate
 * BLOCK_SIZE_K: width of block of A that each thread block load into shared memory
 * BLOCK_SIZE_N: width of block of C that each thread block calculate
 * THREAD_SIZE_X: width of block of C that each thread calculate
 * THREAD_SIZE_Y: height of block of C that each thread calculate
 * LOAD_ELEM_NUM: number of elements loaded at a time, 1, 2 or 4
 * 
 */
template <
    const int BLOCK_SIZE_M,
    const int BLOCK_SIZE_K,
    const int BLOCK_SIZE_N,
    const int THREAD_SIZE_X,
    const int THREAD_SIZE_Y,
    const int LOAD_ELEM_NUM
    > 
__global__ void ApproxInt8GemmForwardKernel(
    int8_t * __restrict__ A,
    int8_t * __restrict__ B,
    int32_t * __restrict__ C,
    const int16_t * __restrict__ lut,
    const int M,
    const int K,
    const int N) {

    static_assert(LOAD_ELEM_NUM == 1 || LOAD_ELEM_NUM == 2 || LOAD_ELEM_NUM == 4, "LOAD_ELEM_NUM should be 1, 2 or 4");
    using LOAD_INT16_T = typename LoadType<4>::short_type;

    // get auxilliary variables for table lookups
    constexpr int BIT_NUM = 8;
    constexpr int ADDRESS_SHIFT = 1 << (BIT_NUM - 1); // shift to positive range; +128; -127->1, 127->255
    constexpr int LUT_COL = LUT_COL_NUM_TABLE[BIT_NUM];
    constexpr int OUT_OF_RANGE = -128; // since we use signed int8, the value is always in range [-127, 127], and we confirm that -128 is not used in the LUT (after shifting, it becomes 0, and we know lut[0,:] = 0 and lut[:,0] = 0)

    // block & thread index
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // thread id in current block
    constexpr int THREAD_X_NUM = BLOCK_SIZE_N / THREAD_SIZE_X;
    constexpr int THREAD_Y_NUM = BLOCK_SIZE_M / THREAD_SIZE_Y;
    static_assert(BLOCK_SIZE_N % THREAD_SIZE_X == 0, "BLOCK_SIZE_N should be divisible by THREAD_SIZE_X");
    static_assert(BLOCK_SIZE_M % THREAD_SIZE_Y == 0, "BLOCK_SIZE_M should be divisible by THREAD_SIZE_Y");
    const int tid = ty * THREAD_X_NUM + tx;

    // total number of threads in a block
    constexpr int THREAD_NUM = THREAD_X_NUM * THREAD_Y_NUM;

    // shared memory
    alignas(4) __shared__ int8_t ATs[BLOCK_SIZE_K][BLOCK_SIZE_M]; // A->ATs: transpose for better memory access
    alignas(4) __shared__ int8_t Bs[BLOCK_SIZE_K][BLOCK_SIZE_N];  // B->Bs: no transpose

    // registers
    register int32_t accum[THREAD_SIZE_Y][THREAD_SIZE_X] = {0};
    register int8_t AReg[THREAD_SIZE_Y];
    register int8_t BReg[THREAD_SIZE_X];

    // thread number in one row/col in the shared memory
    constexpr int AT_THREAD_NUM_PER_COL = BLOCK_SIZE_K / LOAD_ELEM_NUM;
    static_assert(BLOCK_SIZE_K % LOAD_ELEM_NUM == 0, "BLOCK_SIZE_K should be divisible by LOAD_ELEM_NUM");
    constexpr int B_THREAD_NUM_PER_ROW = BLOCK_SIZE_N / LOAD_ELEM_NUM;
    static_assert(BLOCK_SIZE_N % LOAD_ELEM_NUM == 0, "BLOCK_SIZE_N should be divisible by LOAD_ELEM_NUM");

    // (row, col) in the shared memory, loaded by this thread
    const int AT_ROW = tid % AT_THREAD_NUM_PER_COL * LOAD_ELEM_NUM;
    const int AT_COL = tid / AT_THREAD_NUM_PER_COL;
    const int B_ROW = tid / B_THREAD_NUM_PER_ROW;
    const int B_COL = tid % B_THREAD_NUM_PER_ROW * LOAD_ELEM_NUM;

    // row/col stride that thread uses to load multiple rows/cols
    constexpr int AT_COL_STRIDE = THREAD_NUM / AT_THREAD_NUM_PER_COL;
    static_assert(THREAD_NUM % AT_THREAD_NUM_PER_COL == 0, "THREAD_NUM should be divisible by AT_THREAD_NUM_PER_COL");
    constexpr int B_ROW_STRIDE = THREAD_NUM / B_THREAD_NUM_PER_ROW;
    static_assert(THREAD_NUM % B_THREAD_NUM_PER_ROW == 0, "THREAD_NUM should be divisible by B_THREAD_NUM_PER_ROW");

    // initialize the left-top address of A and B in this block
    A = &A[OFFSET(BLOCK_SIZE_M * by, 0, K)];
    B = &B[OFFSET(0, BLOCK_SIZE_N * bx, N)];

    // main loop
    using LOAD_INT8_T = typename LoadType<LOAD_ELEM_NUM>::uchar_type;
    for (int k = 0; k < K; k += BLOCK_SIZE_K) {
        // load data from global memory to shared memory
        #pragma unroll
        for (int ATColOffset = 0; ATColOffset < BLOCK_SIZE_M; ATColOffset += AT_COL_STRIDE) {
            if (BLOCK_SIZE_M * by + AT_COL + ATColOffset < M && AT_ROW + k < K) { // check boundary
                LOAD_INT8_T tmp = FETCH<int8_t, LOAD_INT8_T>(A[OFFSET(AT_COL + ATColOffset, AT_ROW + k, K)]); // transpose
                ATs[AT_ROW][AT_COL + ATColOffset] = tmp.x;
                if constexpr (LOAD_ELEM_NUM >= 2)
                    ATs[AT_ROW + 1][AT_COL + ATColOffset] = tmp.y;
                if constexpr (LOAD_ELEM_NUM == 4) {
                    ATs[AT_ROW + 2][AT_COL + ATColOffset] = tmp.z;
                    ATs[AT_ROW + 3][AT_COL + ATColOffset] = tmp.w;
                }
            }
            else {
                ATs[AT_ROW][AT_COL + ATColOffset] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM >= 2)
                    ATs[AT_ROW + 1][AT_COL + ATColOffset] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM == 4) {
                    ATs[AT_ROW + 2][AT_COL + ATColOffset] = OUT_OF_RANGE;
                    ATs[AT_ROW + 3][AT_COL + ATColOffset] = OUT_OF_RANGE;
                }
            }
        }
        #pragma unroll
        for (int BRowOffset = 0; BRowOffset < BLOCK_SIZE_K; BRowOffset += B_ROW_STRIDE) {
            if (B_ROW + BRowOffset + k < K && BLOCK_SIZE_N * bx + B_COL < N) { // check boundary
                FETCH<int8_t, LOAD_INT8_T>(Bs[B_ROW + BRowOffset][B_COL]) = FETCH<int8_t, LOAD_INT8_T>(B[OFFSET(B_ROW + BRowOffset + k, B_COL, N)]);
            }
            else {
                Bs[B_ROW + BRowOffset][B_COL] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM >= 2)
                    Bs[B_ROW + BRowOffset][B_COL + 1] = OUT_OF_RANGE;
                if constexpr (LOAD_ELEM_NUM == 4) {
                    Bs[B_ROW + BRowOffset][B_COL + 2] = OUT_OF_RANGE;
                    Bs[B_ROW + BRowOffset][B_COL + 3] = OUT_OF_RANGE;
                }
            }
        }
    
        // ensure all threads have loaded the data from global memory to shared memory
        __syncthreads();
        
        // compute C
        #pragma unroll
        for (int kk = 0; kk < BLOCK_SIZE_K; ++kk) {
            // load A from shared memory to register
            #pragma unroll
            for (int threadY = 0; threadY < THREAD_SIZE_Y; threadY += 4)
                FETCH<int8_t, uchar4>(AReg[threadY]) = FETCH<int8_t, uchar4>(ATs[kk][THREAD_SIZE_Y * ty + threadY]);
            // lead B from shared memory to register
            #pragma unroll
            for (int threadX = 0; threadX < THREAD_SIZE_X; threadX += 4)
                FETCH<int8_t, uchar4>(BReg[threadX]) = FETCH<int8_t, uchar4>(Bs[kk][THREAD_SIZE_X * tx + threadX]);
            // MMA
            #pragma unroll
            for (int threadY = 0; threadY < THREAD_SIZE_Y; ++threadY) {
                int8_t aVal = AReg[threadY];
                int aIdx = (int)(aVal) + ADDRESS_SHIFT; // shift to positive range
                #pragma unroll
                for (int threadX = 0; threadX < THREAD_SIZE_X; ++threadX) {
                    int8_t bVal = BReg[threadX];
                    int bIdx = (int)(bVal) + ADDRESS_SHIFT; // shift to positive range
                    accum[threadY][threadX] += __ldg(&lut[aIdx * LUT_COL + bIdx]);
                }
            }
        }

        // ensure all threads have finished the computation
        __syncthreads();
    }

    // store C
    using LOAD_INT32_T = typename LoadType<LOAD_ELEM_NUM>::uint_type;
    const int rowBase = BLOCK_SIZE_M * by + THREAD_SIZE_Y * ty;
    const int colBase = BLOCK_SIZE_N * bx + THREAD_SIZE_X * tx;
    int32_t* Cptr = &C[OFFSET(rowBase, colBase, N)];
    #pragma unroll
    for (int threadY = 0; threadY < THREAD_SIZE_Y; ++threadY) {
        if (rowBase + threadY < M) {
            #pragma unroll
            for (int threadX = 0; threadX < THREAD_SIZE_X; threadX += LOAD_ELEM_NUM) {
                if (colBase + threadX < N) { // check boundary
                    FETCH<int32_t, LOAD_INT32_T>(Cptr[OFFSET(threadY, threadX, N)]) = FETCH<int32_t, LOAD_INT32_T>(accum[threadY][threadX]);
                }
            }
        }
    }
}


/**
 * Compute the forward pass of the approximate gemm operation
 * 
 * @param a_tensor: input, the input tensor A, int8.
 * @param b_tensor: input, the input tensor B, int8.
 * @param c_tensor: output, the output tensor C, int32.
 * @param lut_appmult_tensor: input, the lookup table tensor for approximate multiplication, int16.
 * 
 */
void approx_int8_gemm_forward_gpu(const at::Tensor &a_tensor, const at::Tensor &b_tensor, at::Tensor &c_tensor, const at::Tensor &lut_appmult_tensor) {
    // check quantization bit
    constexpr int BIT_NUM = 8;

    // check input
    CHECK_INPUT(a_tensor, torch::kInt8, "a_tensor");
    CHECK_INPUT(b_tensor, torch::kInt8, "b_tensor");
    CHECK_INPUT(c_tensor, torch::kInt32, "c_tensor");
    CHECK_INPUT(lut_appmult_tensor, torch::kInt16, "lut_appmult_tensor");
    int M = a_tensor.size(0);
    int N = b_tensor.size(1);
    int K = a_tensor.size(1);
    TORCH_CHECK(K == b_tensor.size(0), "b_tensor's shape should be ", K, " x ", N);
    TORCH_CHECK(M == c_tensor.size(0) && N == c_tensor.size(1), "c_tensor's shape should be ", M, " x ", N);
    TORCH_CHECK(lut_appmult_tensor.size(0) == LUT_ELEM_NUM_TABLE[BIT_NUM], "lut_appmult_tensor size should be ", LUT_ELEM_NUM_TABLE[BIT_NUM], ", but got ", lut_appmult_tensor.size(0));

    // set & check device id
    int deviceId = a_tensor.get_device();
    cudaSetDevice(deviceId);
    TORCH_CHECK(deviceId == b_tensor.get_device(), "device id not match");
    TORCH_CHECK(deviceId == c_tensor.get_device(), "device id not match");
    TORCH_CHECK(deviceId == lut_appmult_tensor.get_device(), "device id not match");

    // get data ptr
    int8_t *a = a_tensor.data_ptr<int8_t>();
    int8_t *b = b_tensor.data_ptr<int8_t>();
    int32_t *c = c_tensor.data_ptr<int32_t>();
    const int16_t *lut = lut_appmult_tensor.data_ptr<int16_t>();
    
    // kernel parameters
    // good configuration on RTX 3090 and A100
    constexpr int BLOCK_SIZE_M = 128;
    constexpr int BLOCK_SIZE_K = 8;
    constexpr int BLOCK_SIZE_N = 128;
    constexpr int THREAD_SIZE_X = 8;
    constexpr int THREAD_SIZE_Y = 8;
    static_assert(THREAD_SIZE_X == THREAD_SIZE_Y, "THREAD_SIZE_X should be equal to THREAD_SIZE_Y");
    static_assert((THREAD_SIZE_X % 4) == 0, "THREAD_SIZE_X should be divisible by 4");
    static_assert((THREAD_SIZE_Y % 4) == 0, "THREAD_SIZE_Y should be divisible by 4");
    dim3 dimGrid(CEIL_DIV(N, BLOCK_SIZE_N), CEIL_DIV(M, BLOCK_SIZE_M));
    dim3 dimBlock(BLOCK_SIZE_N / THREAD_SIZE_X, BLOCK_SIZE_M / THREAD_SIZE_Y);

    // launch kernel
    if ((M & 3) == 0 && (K & 3) == 0 && (N & 3) == 0)
        ApproxInt8GemmForwardKernel<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_X, THREAD_SIZE_Y, 4> <<<dimGrid, dimBlock>>> (a, b, c, lut, M, K, N);
    else if ((M & 1) == 0 && (K & 1) == 0 && (N & 1) == 0)
        ApproxInt8GemmForwardKernel<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_X, THREAD_SIZE_Y, 2> <<<dimGrid, dimBlock>>> (a, b, c, lut, M, K, N);
    else
        ApproxInt8GemmForwardKernel<BLOCK_SIZE_M, BLOCK_SIZE_K, BLOCK_SIZE_N, THREAD_SIZE_X, THREAD_SIZE_Y, 1> <<<dimGrid, dimBlock>>> (a, b, c, lut, M, K, N);

    // check error
    cudaError_t err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, "Kernel launch failed: ", cudaGetErrorString(err));
}
