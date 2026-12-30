#ifndef CONV_HPP
#define CONV_HPP

#include "model.hpp"
#include "tensor.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <unsupported/Eigen/CXX11/Tensor>

namespace demucscpp
{

template <int kernel_height, int kernel_width, int stride_height,
          int stride_width, int pad_height, int pad_width, int dilation_height,
          int dilation_width>
inline Eigen::MatrixXf im2col(const Eigen::Tensor3dXf &input)
{
    // Adjust the calculation of height_col and width_col for dilation
    int in_channels = input.dimension(0);
    int in_height = input.dimension(1);
    int in_width = input.dimension(2);

    // Apply floating point division before ceiling to correctly calculate
    // dimensions
    int height_col =
        static_cast<int>(std::ceil((in_height + 2 * pad_height -
                                    dilation_height * (kernel_height - 1) - 1) /
                                   float(stride_height)) +
                         1);
    int width_col =
        static_cast<int>(std::ceil((in_width + 2 * pad_width -
                                    dilation_width * (kernel_width - 1) - 1) /
                                   float(stride_width)) +
                         1);

    Eigen::MatrixXf output(height_col * width_col,
                           in_channels * kernel_height * kernel_width);
    output.setZero();

    for (int c = 0; c < in_channels; c++)
    {
        for (int kh = 0; kh < kernel_height; kh++)
        {
            for (int kw = 0; kw < kernel_width; kw++)
            {
                for (int h = 0; h < height_col; h++)
                {
                    for (int w = 0; w < width_col; w++)
                    {
                        int h_pad = h * stride_height + kh * dilation_height -
                                    pad_height;
                        int w_pad =
                            w * stride_width + kw * dilation_width - pad_width;
                        if (h_pad >= 0 && h_pad < in_height && w_pad >= 0 &&
                            w_pad < in_width)
                        {
                            output(h * width_col + w,
                                   c * kernel_height * kernel_width +
                                       kh * kernel_width + kw) =
                                input(c, h_pad, w_pad);
                        }
                    }
                }
            }
        }
    }

    return output;
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width, bool GELU>
static Eigen::Tensor3dXf conv2d_chunked_impl(const Eigen::Tensor3dXf &x,
                                             const Eigen::Tensor4dXf &w,
                                             const Eigen::Tensor1dXf &b)
{
    // Chunked im2col + GEMM: identical math to the original conv2d, but the
    // im2col matrix is built in bounded row chunks to cap peak memory.
    const int in_height = x.dimension(1);
    const int in_width = x.dimension(2);

    const int out_height =
        static_cast<int>(std::ceil(
            (float)(in_height + 2 * pad_height - (kernel_height - 1) - 1) /
            stride_height)) +
        1;
    const int out_width =
        static_cast<int>(std::ceil(
            (float)(in_width + 2 * pad_width - (kernel_width - 1) - 1) /
            stride_width)) +
        1;

    const int K = in_channels * kernel_height * kernel_width;
    Eigen::Tensor4dXf w_swapped = w.shuffle(Eigen::array<int, 4>({0, 3, 2, 1}));
    Eigen::Tensor2dXf reshaped_weights_tensor =
        w_swapped.reshape(Eigen::array<int, 2>{out_channels, K});
    Eigen::MatrixXf reshaped_weights = Eigen::Map<Eigen::MatrixXf>(
        reshaped_weights_tensor.data(), out_channels, K);

    Eigen::Tensor3dXf y_out(out_channels, out_height, out_width);
    y_out.setZero();

    const size_t budget = 24ull * 1024 * 1024;
    const size_t row_bytes = (size_t)K * sizeof(float);
    int chunk_h = (int)(budget / (row_bytes * (size_t)(out_width > 0 ? out_width : 1)));
    if (chunk_h < 1)
        chunk_h = 1;
    if (chunk_h > out_height)
        chunk_h = out_height;

    for (int h0 = 0; h0 < out_height; h0 += chunk_h)
    {
        const int h1 = std::min(out_height, h0 + chunk_h);
        const int rows = (h1 - h0) * out_width;
        Eigen::MatrixXf col = Eigen::MatrixXf::Zero(rows, K);

        for (int c = 0; c < in_channels; c++)
        {
            for (int kh = 0; kh < kernel_height; kh++)
            {
                for (int kw = 0; kw < kernel_width; kw++)
                {
                    const int col_base =
                        c * kernel_height * kernel_width + kh * kernel_width + kw;
                    for (int h = h0; h < h1; h++)
                    {
                        const int h_pad =
                            h * stride_height + kh * dilation_height - pad_height;
                        if (h_pad < 0 || h_pad >= in_height)
                            continue;
                        for (int w_ = 0; w_ < out_width; w_++)
                        {
                            const int w_pad = w_ * stride_width +
                                              kw * dilation_width - pad_width;
                            if (w_pad < 0 || w_pad >= in_width)
                                continue;
                            col((h - h0) * out_width + w_, col_base) =
                                x(c, h_pad, w_pad);
                        }
                    }
                }
            }
        }

        Eigen::MatrixXf result = col * reshaped_weights.transpose();
        for (int chout = 0; chout < out_channels; chout++)
        {
            const float bias = b(chout);
            for (int h = h0; h < h1; h++)
            {
                for (int w_ = 0; w_ < out_width; w_++)
                {
                    float value = result((h - h0) * out_width + w_, chout) + bias;
                    if (GELU)
                        value = 0.5f * value * (1.0f + std::erf(value / std::sqrt(2.0f)));
                    y_out(chout, h, w_) = value;
                }
            }
        }
    }

    return y_out;
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d(const Eigen::Tensor3dXf &x, const Eigen::Tensor4dXf &w,
                         const Eigen::Tensor1dXf &b)
{
    return conv2d_chunked_impl<in_channels, out_channels, kernel_height,
                               kernel_width, stride_height, stride_width,
                               pad_height, pad_width, dilation_height,
                               dilation_width, false>(x, w, b);
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d_fused_gelu(const Eigen::Tensor3dXf &x,
                                    const Eigen::Tensor4dXf &w,
                                    const Eigen::Tensor1dXf &b)
{
    return conv2d_chunked_impl<in_channels, out_channels, kernel_height,
                               kernel_width, stride_height, stride_width,
                               pad_height, pad_width, dilation_height,
                               dilation_width, true>(x, w, b);
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d(const Eigen::Tensor3dXf &x, const Eigen::Tensor3dXf &w,
                         const Eigen::Tensor1dXf &b)
{
    // copy w into a 4d tensor with trailing (,1) dimension
    Eigen::Tensor4dXf w_4d = w.reshape(Eigen::array<int, 4>{
        {(int)w.dimension(0), (int)w.dimension(1), (int)w.dimension(2), 1}});

    // move 0 axis to the end
    Eigen::Tensor3dXf x_shuff = x.shuffle(Eigen::array<int, 3>({1, 2, 0}));

    // do 2d convolution inference here
    // treating the in_freq dimension as a width dimension with a no-op kernel
    Eigen::Tensor3dXf y_out =
        demucscpp::conv2d<in_channels, out_channels, kernel_size, 1, stride, 1,
                          pad, 0, dilation, 1>(x_shuff, w_4d, b);

    // move end axis to the front
    Eigen::Tensor3dXf y_out_shuf =
        y_out.shuffle(Eigen::array<int, 3>({2, 0, 1}));
    return y_out_shuf;
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d_fused_gelu(const Eigen::Tensor3dXf &x,
                                    const Eigen::Tensor3dXf &w,
                                    const Eigen::Tensor1dXf &b)
{
    // copy w into a 4d tensor with trailing (,1) dimension
    Eigen::Tensor4dXf w_4d = w.reshape(Eigen::array<int, 4>{
        {(int)w.dimension(0), (int)w.dimension(1), (int)w.dimension(2), 1}});

    // move 0 axis to the end
    Eigen::Tensor3dXf x_shuff = x.shuffle(Eigen::array<int, 3>({1, 2, 0}));

    // do 2d convolution inference here
    // treating the in_freq dimension as a width dimension with a no-op kernel
    Eigen::Tensor3dXf y_out =
        demucscpp::conv2d_fused_gelu<in_channels, out_channels, kernel_size, 1,
                                     stride, 1, pad, 0, dilation, 1>(x_shuff,
                                                                     w_4d, b);

    // move end axis to the front
    Eigen::Tensor3dXf y_out_shuf =
        y_out.shuffle(Eigen::array<int, 3>({2, 0, 1}));
    return y_out_shuf;
}

template <int kernel_height, int kernel_width, int stride_height,
          int stride_width, int pad_height, int pad_width, int dilation_height,
          int dilation_width>
Eigen::MatrixXf im2col_transposed(const Eigen::Tensor3dXf &input)
{
    int channels = input.dimension(0);
    int input_height = input.dimension(1);
    int input_width = input.dimension(2);

    int effective_kernel_height =
        kernel_height + (kernel_height - 1) * (dilation_height - 1);
    int effective_kernel_width =
        kernel_width + (kernel_width - 1) * (dilation_width - 1);

    int expanded_height =
        (input_height - 1) * stride_height + effective_kernel_height;
    int expanded_width =
        (input_width - 1) * stride_width + effective_kernel_width;

    Eigen::MatrixXf output =
        Eigen::MatrixXf::Zero(expanded_height * expanded_width,
                              channels * kernel_height * kernel_width);

    for (int c = 0; c < channels; ++c)
    {
        for (int kh = 0; kh < kernel_height; ++kh)
        {
            for (int kw = 0; kw < kernel_width; ++kw)
            {
                for (int h = 0; h < input_height; ++h)
                {
                    for (int w = 0; w < input_width; ++w)
                    {
                        int expanded_h = h * stride_height +
                                         (kh * dilation_height) - pad_height;
                        int expanded_w = w * stride_width +
                                         (kw * dilation_width) - pad_width;
                        if (expanded_h >= 0 && expanded_h < expanded_height &&
                            expanded_w >= 0 && expanded_w < expanded_width)
                        {
                            int col_index =
                                expanded_h * expanded_width + expanded_w;
                            int row_index = c * kernel_height * kernel_width +
                                            kh * kernel_width + kw;
                            output(col_index, row_index) = input(c, h, w);
                        }
                    }
                }
            }
        }
    }

    return output;
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width, bool GELU>
static Eigen::Tensor3dXf conv2d_tr_chunked_impl(const Eigen::Tensor3dXf &x,
                                                const Eigen::Tensor4dXf &w,
                                                const Eigen::Tensor1dXf &b)
{
    // Chunked transposed convolution: identical math to conv2d_tr, but the
    // expanded im2col matrix is built in bounded row-chunks of expanded height.
    const int in_height = x.dimension(1);
    const int in_width = x.dimension(2);

    const int effective_kernel_height =
        kernel_height + (kernel_height - 1) * (dilation_height - 1);
    const int effective_kernel_width =
        kernel_width + (kernel_width - 1) * (dilation_width - 1);

    const int out_height = (in_height - 1) * stride_height +
                           effective_kernel_height - 2 * pad_height;
    const int out_width = (in_width - 1) * stride_width +
                          effective_kernel_width - 2 * pad_width;

    const int expanded_height =
        (in_height - 1) * stride_height + effective_kernel_height;
    const int expanded_width =
        (in_width - 1) * stride_width + effective_kernel_width;

    const int K = in_channels * kernel_height * kernel_width;
    Eigen::Tensor4dXf w_swapped = w.shuffle(Eigen::array<int, 4>({1, 3, 2, 0}));
    Eigen::Tensor2dXf reshaped_weights_tensor =
        w_swapped.reshape(Eigen::array<int, 2>{out_channels, K});
    Eigen::MatrixXf reshaped_weights = Eigen::Map<Eigen::MatrixXf>(
        reshaped_weights_tensor.data(), out_channels, K);

    Eigen::Tensor3dXf y_out(out_channels, out_height, out_width);
    y_out.setZero();

    const size_t budget = 24ull * 1024 * 1024;
    const size_t row_bytes = (size_t)K * sizeof(float);
    int chunk_h =
        (int)(budget / (row_bytes * (size_t)(expanded_width > 0 ? expanded_width : 1)));
    if (chunk_h < 1)
        chunk_h = 1;
    if (chunk_h > expanded_height)
        chunk_h = expanded_height;

    for (int eh0 = 0; eh0 < expanded_height; eh0 += chunk_h)
    {
        const int eh1 = std::min(expanded_height, eh0 + chunk_h);
        const int rows = (eh1 - eh0) * expanded_width;
        Eigen::MatrixXf col = Eigen::MatrixXf::Zero(rows, K);

        for (int c = 0; c < in_channels; c++)
        {
            for (int kh = 0; kh < kernel_height; kh++)
            {
                const int kh_off = kh * dilation_height;
                for (int kw = 0; kw < kernel_width; kw++)
                {
                    const int kw_off = kw * dilation_width;
                    const int col_base =
                        c * kernel_height * kernel_width + kh * kernel_width + kw;
                    // input rows h whose expanded row falls in [eh0, eh1)
                    const int num0 = eh0 + pad_height - kh_off;
                    const int num1 = eh1 + pad_height - kh_off;
                    int h_start =
                        num0 <= 0 ? 0 : (num0 + stride_height - 1) / stride_height;
                    int h_end =
                        num1 <= 0 ? 0 : (num1 + stride_height - 1) / stride_height;
                    if (h_start < 0)
                        h_start = 0;
                    if (h_end > in_height)
                        h_end = in_height;

                    for (int h = h_start; h < h_end; h++)
                    {
                        const int expanded_h =
                            h * stride_height + kh_off - pad_height;
                        if (expanded_h < eh0 || expanded_h >= eh1)
                            continue;
                        for (int w = 0; w < in_width; w++)
                        {
                            const int expanded_w =
                                w * stride_width + kw_off - pad_width;
                            if (expanded_w < 0 || expanded_w >= expanded_width)
                                continue;
                            col((expanded_h - eh0) * expanded_width + expanded_w,
                                col_base) = x(c, h, w);
                        }
                    }
                }
            }
        }

        Eigen::MatrixXf result = col * reshaped_weights.transpose();
        for (int chout = 0; chout < out_channels; chout++)
        {
            const float bias = b(chout);
            for (int oh = eh0; oh < eh1 && oh < out_height; oh++)
            {
                for (int ow = 0; ow < out_width; ow++)
                {
                    float value =
                        result((oh - eh0) * expanded_width + ow, chout) + bias;
                    if (GELU)
                        value = 0.5f * value * (1.0f + std::erf(value / std::sqrt(2.0f)));
                    y_out(chout, oh, ow) = value;
                }
            }
        }
    }

    return y_out;
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d_tr(const Eigen::Tensor3dXf &x,
                            const Eigen::Tensor4dXf &w,
                            const Eigen::Tensor1dXf &b)
{
    return conv2d_tr_chunked_impl<in_channels, out_channels, kernel_height,
                                  kernel_width, stride_height, stride_width,
                                  pad_height, pad_width, dilation_height,
                                  dilation_width, false>(x, w, b);
}

template <int in_channels, int out_channels, int kernel_height,
          int kernel_width, int stride_height, int stride_width, int pad_height,
          int pad_width, int dilation_height, int dilation_width>
Eigen::Tensor3dXf conv2d_tr_fused_gelu(const Eigen::Tensor3dXf &x,
                                       const Eigen::Tensor4dXf &w,
                                       const Eigen::Tensor1dXf &b)
{
    return conv2d_tr_chunked_impl<in_channels, out_channels, kernel_height,
                                  kernel_width, stride_height, stride_width,
                                  pad_height, pad_width, dilation_height,
                                  dilation_width, true>(x, w, b);
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d_tr(const Eigen::Tensor3dXf &x,
                            const Eigen::Tensor3dXf &w,
                            const Eigen::Tensor1dXf &b)
{
    // Convert 1D convolution to 2D convolution by adding an extra dimension
    Eigen::Tensor4dXf w_4d = w.reshape(Eigen::array<int, 4>{
        {(int)w.dimension(0), (int)w.dimension(1), (int)w.dimension(2), 1}});

    // Move 0 axis to the end
    Eigen::Tensor3dXf x_shuff = x.shuffle(Eigen::array<int, 3>({1, 2, 0}));

    // Call the 2D transposed convolution function
    Eigen::Tensor3dXf y_out =
        conv2d_tr<in_channels, out_channels, kernel_size, 1, stride, 1, pad, 0,
                  dilation, 1>(x_shuff, w_4d, b);

    // Move end axis to the front
    Eigen::Tensor3dXf y_out_shuf =
        y_out.shuffle(Eigen::array<int, 3>({2, 0, 1}));

    return y_out_shuf;
}

template <int in_channels, int out_channels, int kernel_size, int stride,
          int pad, int dilation>
Eigen::Tensor3dXf conv1d_tr_fused_gelu(const Eigen::Tensor3dXf &x,
                                       const Eigen::Tensor3dXf &w,
                                       const Eigen::Tensor1dXf &b)
{
    // Convert 1D convolution to 2D convolution by adding an extra dimension
    Eigen::Tensor4dXf w_4d = w.reshape(Eigen::array<int, 4>{
        {(int)w.dimension(0), (int)w.dimension(1), (int)w.dimension(2), 1}});

    // Move 0 axis to the end
    Eigen::Tensor3dXf x_shuff = x.shuffle(Eigen::array<int, 3>({1, 2, 0}));

    // Call the 2D transposed convolution function
    Eigen::Tensor3dXf y_out =
        conv2d_tr_fused_gelu<in_channels, out_channels, kernel_size, 1, stride,
                             1, pad, 0, dilation, 1>(x_shuff, w_4d, b);

    // Move end axis to the front
    Eigen::Tensor3dXf y_out_shuf =
        y_out.shuffle(Eigen::array<int, 3>({2, 0, 1}));

    return y_out_shuf;
}

} // namespace demucscpp

#endif // CONV_HPP
