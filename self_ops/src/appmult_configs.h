#ifndef APPROX_MULT_H
#define APPROX_MULT_H


#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <texture_fetch_functions.h>


const int LUT_ROW_NUM_TABLE[] = {
    -1, // 0-bit
    -1, // 1-bit
    -1, // 2-bit
    -1, // 3-bit
    (1 << 4) - 1 + 2, // 4-bit
    -1, // 5-bit
    (1 << 6) - 1 + 2, // 6-bit
    (1 << 7) - 1 + 2, // 7-bit
    (1 << 8) - 1 + 2, // 8-bit
};
const int LUT_COL_NUM_TABLE[] = {
    -1, // 0-bit
    -1, // 1-bit
    -1, // 2-bit
    -1, // 3-bit
    (1 << 4) - 1 + 3, // 4-bit
    -1, // 5-bit
    (1 << 6) - 1 + 3, // 6-bit
    (1 << 7) - 1 + 3, // 7-bit
    (1 << 8) - 1 + 3, // 8-bit
};
const int LUT_ELEM_NUM_TABLE[] = {
    -1, // 0-bit
    -1, // 1-bit
    -1, // 2-bit
    -1, // 3-bit
    (LUT_ROW_NUM_TABLE[4] * LUT_COL_NUM_TABLE[4]) + 718, // 4-bit
    -1, // 5-bit
    (LUT_ROW_NUM_TABLE[6] * LUT_COL_NUM_TABLE[6]) + 830, // 6-bit
    (LUT_ROW_NUM_TABLE[7] * LUT_COL_NUM_TABLE[7]) + 638, // 7-bit
    (LUT_ROW_NUM_TABLE[8] * LUT_COL_NUM_TABLE[8]) + 254, // 8-bit
};


// // save LUT to the texture memory (only if QUANTIZATION_BIT == 8)
// template <typename T>
// static cudaTextureObject_t CreateLUTTextureObject(T *d_lut, size_t lutSize) {
//     cudaResourceDesc resDesc;
//     memset(&resDesc, 0, sizeof(resDesc));
//     resDesc.resType = cudaResourceTypeLinear;
//     resDesc.res.linear.devPtr = d_lut;
//     resDesc.res.linear.desc = cudaCreateChannelDesc<T>();
//     resDesc.res.linear.sizeInBytes = lutSize * sizeof(T);

//     cudaTextureDesc texDesc;
//     memset(&texDesc, 0, sizeof(texDesc));
//     texDesc.addressMode[0] = cudaAddressModeClamp;  // Clamp outside access to the edges
//     texDesc.filterMode = cudaFilterModePoint;       // No filtering, just fetch the nearest
//     texDesc.readMode = cudaReadModeElementType;
//     texDesc.normalizedCoords = 0;                   // Access with non-normalized coordinates

//     cudaTextureObject_t texObj = 0;
//     cudaCreateTextureObject(&texObj, &resDesc, &texDesc, nullptr);
    
//     return texObj;
// }


#endif