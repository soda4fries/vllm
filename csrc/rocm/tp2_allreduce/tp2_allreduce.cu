// Large-message BF16 all-reduce for two gfx950 GPUs over XGMI.
//
// Each rank reads its input directly, pushes it to the peer's IPC scratch and
// reduces `in + scratch -> out`, so no buffer registration is needed and the
// kernel is safe under graph capture. Per-block sequence counters advance on
// the device. Every block owns a four-slot ring, so pushing tile j overlaps
// reducing tile j - 1.
//
// Tiles are sent with a lossless shared-exponent code: each wave encodes 256
// 16-byte chunks into 12-bit values relative to a base exponent, and groups
// with subnormals, Inf/NaN or an exponent span above 14 are sent raw.
//
// Both ranks add in rank order in FP32 and round once to BF16, which matches
// AITER's two-stage custom all-reduce bit for bit. The source is compiled with
// denormals flushed, like AITER.

#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/device.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx950__)
  #define TP2_AR_DEVICE_ENABLED 1
#endif

namespace tp2_allreduce {

using Vec4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kMaxBlocks = 128;
constexpr uint32_t kRingDepth = 4;
// 64 KiB of BF16 per tile.
constexpr uint32_t kTileN16 = 4096;

// One ring slot holds a worst-case coded tile: packed words, base exponents,
// the raw fourth dword of uncoded groups and a tail of under 256 chunks.
[[maybe_unused]] constexpr size_t kSlotPackedOff = 0;
constexpr size_t kSlotBasesOff = size_t{12} * kTileN16;
constexpr size_t kSlotSpillOff =
    (kSlotBasesOff + kTileN16 / 4 + 255) & ~size_t{255};
constexpr size_t kSlotTailOff =
    (kSlotSpillOff + size_t{4} * kTileN16 + 255) & ~size_t{255};
constexpr size_t kSlotBytes = (kSlotTailOff + 256 * 16 + 255) & ~size_t{255};
constexpr size_t kScratchBytes = size_t{kMaxBlocks} * kRingDepth * kSlotBytes;

struct alignas(64) BlockFlags {
  uint32_t ready_seq;
  uint32_t done_seq;
  uint32_t pad[14];
};
static_assert(sizeof(BlockFlags) == 64);

constexpr size_t kFlagsBytes = size_t{kMaxBlocks} * sizeof(BlockFlags);
constexpr size_t kSeqBytes = size_t{kMaxBlocks} * sizeof(uint32_t);

#ifdef TP2_AR_DEVICE_ENABLED

constexpr uint64_t kSpinMax = 4000000000ULL;

__device__ __forceinline__ bool seq_behind(uint32_t flag, uint32_t want) {
  return static_cast<int32_t>(flag - want) < 0;
}

// Publish a slot after every wave's stores have drained.
template <int Order>
__device__ __forceinline__ void publish(uint32_t* peer_seq, uint32_t sq) {
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (threadIdx.x == 0) {
    __scoped_atomic_store_n(peer_seq, sq, Order, __MEMORY_SCOPE_SYSTEM);
  }
}

__device__ __forceinline__ void wait_for(const uint32_t* my_seq, uint32_t sq,
                                         bool acquire) {
  if (threadIdx.x == 0) {
    uint64_t spins = 0;
    while (seq_behind(
        __scoped_atomic_load_n(my_seq, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM),
        sq)) {
      if (++spins > kSpinMax) __builtin_trap();
      __builtin_amdgcn_s_sleep(1);
    }
    if (acquire) {
      __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
  }
  __syncthreads();
  asm volatile("" ::: "memory");
}

__device__ __forceinline__ uint32_t add_bf16x2(uint32_t a, uint32_t b) {
  const float2 sum = make_float2(
      __uint_as_float(a << 16) + __uint_as_float(b << 16),
      __uint_as_float(a & 0xffff0000u) + __uint_as_float(b & 0xffff0000u));
  const __hip_bfloat162 r = __float22bfloat162_rn(sum);
  uint32_t out;
  __builtin_memcpy(&out, &r, sizeof(out));
  return out;
}

// Rank 0's value is always the left operand.
__device__ __forceinline__ Vec4 add_ordered(Vec4 local, Vec4 peer, int rank) {
  const Vec4 a = rank == 0 ? local : peer;
  const Vec4 b = rank == 0 ? peer : local;
  return Vec4{add_bf16x2(a[0], b[0]), add_bf16x2(a[1], b[1]),
              add_bf16x2(a[2], b[2]), add_bf16x2(a[3], b[3])};
}

__device__ __forceinline__ void encode_chunk(Vec4 v, uint32_t base,
                                             uint32_t out[3]) {
  uint32_t c[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t u = (v[i >> 1] >> ((i & 1) * 16)) & 0xffffu;
    const uint32_t e = (u >> 7) & 0xffu;
    const uint32_t off = e ? ((e - base + 1u) & 15u) : 0u;
    c[i] = ((u >> 15) << 11) | ((u & 0x7fu) << 4) | off;
  }
  out[0] = c[0] | (c[1] << 12) | (c[2] << 24);
  out[1] = (c[2] >> 8) | (c[3] << 4) | (c[4] << 16) | (c[5] << 28);
  out[2] = (c[5] >> 4) | (c[6] << 8) | (c[7] << 20);
}

__device__ __forceinline__ Vec4 decode_chunk(const uint32_t w[3],
                                             uint32_t base) {
  const uint32_t c[8] = {w[0] & 0xfffu,
                         (w[0] >> 12) & 0xfffu,
                         (w[0] >> 24) | ((w[1] & 0xfu) << 8),
                         (w[1] >> 4) & 0xfffu,
                         (w[1] >> 16) & 0xfffu,
                         (w[1] >> 28) | ((w[2] & 0xffu) << 4),
                         (w[2] >> 8) & 0xfffu,
                         w[2] >> 20};
  uint32_t u[8];
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t off = c[i] & 15u;
    const uint32_t exp = off ? (base + off - 1u) : 0u;
    u[i] = ((c[i] >> 11) << 15) | (exp << 7) | ((c[i] >> 4) & 0x7fu);
  }
  return Vec4{u[0] | (u[1] << 16), u[2] | (u[3] << 16), u[4] | (u[5] << 16),
              u[6] | (u[7] << 16)};
}

__device__ __forceinline__ void push_tile(const Vec4* __restrict__ in4,
                                          uint32_t s0, uint32_t cnt,
                                          char* __restrict__ slot) {
  Vec4* packed = reinterpret_cast<Vec4*>(slot + kSlotPackedOff);
  uint32_t* bases = reinterpret_cast<uint32_t*>(slot + kSlotBasesOff);
  Vec4* spill = reinterpret_cast<Vec4*>(slot + kSlotSpillOff);
  Vec4* tail = reinterpret_cast<Vec4*>(slot + kSlotTailOff);
  const uint32_t lane = threadIdx.x & 63u;
  const uint32_t nwaves = blockDim.x >> 6;
  const uint32_t ngroups = cnt >> 8;

  for (uint32_t g = threadIdx.x >> 6; g < ngroups; g += nwaves) {
    const uint32_t k0 = s0 + (g << 8);
    Vec4 v[4];
  #pragma unroll
    for (int c = 0; c < 4; ++c) v[c] = in4[k0 + 64u * c + lane];

    uint32_t emin = 255u, emax = 0u, bad = 0u;
  #pragma unroll
    for (int c = 0; c < 4; ++c) {
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint32_t u = (v[c][i >> 1] >> ((i & 1) * 16)) & 0xffffu;
        const uint32_t e = (u >> 7) & 0xffu;
        if (e) {
          emin = e < emin ? e : emin;
          emax = e > emax ? e : emax;
        }
        bad |= static_cast<uint32_t>(e == 0u && (u & 0x7fu) != 0u) |
               static_cast<uint32_t>(e == 255u);
      }
    }
    const uint32_t cand = emin == 255u ? 1u : emin;
    const uint32_t base = (bad || emax > cand + 14u) ? 0xffu : cand;
    const bool raw = base == 0xffu;

    uint32_t w[4][3];
  #pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (raw) {
        w[c][0] = v[c][0];
        w[c][1] = v[c][1];
        w[c][2] = v[c][2];
      } else {
        encode_chunk(v[c], base, w[c]);
      }
    }
    const uint32_t pbase = g * 192u;
    packed[pbase + lane] = Vec4{w[0][0], w[0][1], w[0][2], w[1][0]};
    packed[pbase + 64u + lane] = Vec4{w[1][1], w[1][2], w[2][0], w[2][1]};
    packed[pbase + 128u + lane] = Vec4{w[2][2], w[3][0], w[3][1], w[3][2]};

    // Lanes 0..15 each store the bases of four consecutive lanes.
    const uint32_t src = (lane & 15u) << 2;
    uint32_t word = 0;
  #pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
      word |= static_cast<uint32_t>(__builtin_amdgcn_ds_bpermute(
                  static_cast<int>((src + j) << 2), static_cast<int>(base)))
              << (8 * j);
    }
    if (lane < 16u) bases[g * 16u + lane] = word;
    if (raw) spill[g * 64u + lane] = Vec4{v[0][3], v[1][3], v[2][3], v[3][3]};
  }

  const uint32_t tail_start = ngroups << 8;
  for (uint32_t i = threadIdx.x; i < cnt - tail_start; i += blockDim.x) {
    tail[i] = in4[s0 + tail_start + i];
  }
}

__device__ __forceinline__ void reduce_tile(const Vec4* __restrict__ in4,
                                            Vec4* __restrict__ out4,
                                            uint32_t s0, uint32_t cnt,
                                            const char* __restrict__ slot,
                                            int rank) {
  const Vec4* packed = reinterpret_cast<const Vec4*>(slot + kSlotPackedOff);
  const uint32_t* bases =
      reinterpret_cast<const uint32_t*>(slot + kSlotBasesOff);
  const Vec4* spill = reinterpret_cast<const Vec4*>(slot + kSlotSpillOff);
  const Vec4* tail = reinterpret_cast<const Vec4*>(slot + kSlotTailOff);
  const uint32_t lane = threadIdx.x & 63u;
  const uint32_t nwaves = blockDim.x >> 6;
  const uint32_t ngroups = cnt >> 8;

  for (uint32_t g = threadIdx.x >> 6; g < ngroups; g += nwaves) {
    const uint32_t k0 = s0 + (g << 8);
    const uint32_t pbase = g * 192u;
    const uint32_t base =
        (bases[g * 16u + (lane >> 2)] >> ((lane & 3u) * 8u)) & 0xffu;
    const Vec4 p0 = packed[pbase + lane];
    const Vec4 p1 = packed[pbase + 64u + lane];
    const Vec4 p2 = packed[pbase + 128u + lane];
    const uint32_t w[4][3] = {{p0[0], p0[1], p0[2]},
                              {p0[3], p1[0], p1[1]},
                              {p1[2], p1[3], p2[0]},
                              {p2[1], p2[2], p2[3]}};
    if (base == 0xffu) {
      const Vec4 sp = spill[g * 64u + lane];
  #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t idx = k0 + 64u * c + lane;
        out4[idx] =
            add_ordered(in4[idx], Vec4{w[c][0], w[c][1], w[c][2], sp[c]}, rank);
      }
    } else {
  #pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint32_t idx = k0 + 64u * c + lane;
        out4[idx] = add_ordered(in4[idx], decode_chunk(w[c], base), rank);
      }
    }
  }

  const uint32_t tail_start = ngroups << 8;
  for (uint32_t i = threadIdx.x; i < cnt - tail_start; i += blockDim.x) {
    const uint32_t idx = s0 + tail_start + i;
    out4[idx] = add_ordered(in4[idx], tail[i], rank);
  }
}

#endif  // TP2_AR_DEVICE_ENABLED

__global__ __launch_bounds__(512) void ring_push_kernel(
    const Vec4* __restrict__ in4, Vec4* __restrict__ out4,
    char* __restrict__ peer_scratch, const char* __restrict__ my_scratch,
    BlockFlags* __restrict__ peer_flags,
    const BlockFlags* __restrict__ my_flags, uint32_t* __restrict__ seq_ctrs,
    uint32_t n16, int rank) {
#ifdef TP2_AR_DEVICE_ENABLED
  const uint32_t b = blockIdx.x;
  const uint32_t per_blk =
      (((n16 + gridDim.x - 1u) / gridDim.x) + 255u) & ~255u;
  const uint32_t b_start = b * per_blk;
  if (b_start >= n16) return;
  const uint32_t b_end = b_start + per_blk < n16 ? b_start + per_blk : n16;
  const uint32_t ntiles = (b_end - b_start + kTileN16 - 1u) / kTileN16;

  __shared__ uint32_t s_base_seq;
  if (threadIdx.x == 0) {
    const uint32_t old = seq_ctrs[b];
    seq_ctrs[b] = old + ntiles;
    s_base_seq = old + 1u;
  }
  __syncthreads();
  const uint32_t base_seq = s_base_seq;

  const size_t blk_off = size_t{b} * kRingDepth * kSlotBytes;
  BlockFlags* const pf = &peer_flags[b];
  const BlockFlags* const mf = &my_flags[b];

  for (uint32_t step = 0; step <= ntiles; ++step) {
    if (step < ntiles) {
      const uint32_t sq = base_seq + step;
      const uint32_t s0 = b_start + step * kTileN16;
      const uint32_t cnt = (s0 + kTileN16 < b_end ? s0 + kTileN16 : b_end) - s0;
      // The peer has drained this slot from kRingDepth tiles ago.
      wait_for(&mf->done_seq, sq - kRingDepth, false);
      push_tile(in4, s0, cnt,
                peer_scratch + blk_off +
                    size_t{(sq - 1u) & (kRingDepth - 1u)} * kSlotBytes);
      publish<__ATOMIC_RELEASE>(&pf->ready_seq, sq);
    }
    if (step > 0) {
      const uint32_t sq = base_seq + step - 1u;
      const uint32_t s0 = b_start + (step - 1u) * kTileN16;
      const uint32_t cnt = (s0 + kTileN16 < b_end ? s0 + kTileN16 : b_end) - s0;
      wait_for(&mf->ready_seq, sq, true);
      reduce_tile(in4, out4, s0, cnt,
                  my_scratch + blk_off +
                      size_t{(sq - 1u) & (kRingDepth - 1u)} * kSlotBytes,
                  rank);
      publish<__ATOMIC_RELAXED>(&pf->done_seq, sq);
    }
  }
#else
  __builtin_trap();
#endif
}

// Residual add and RMSNorm after the all-reduce, in the operation order of
// AITER's two-stage fused all-reduce + RMSNorm.
template <int TNUM>
__global__ __launch_bounds__(TNUM, 1) void add_rms_norm_kernel(
    const Vec4* __restrict__ ar_out, const Vec4* __restrict__ res_in,
    Vec4* __restrict__ res_out, Vec4* __restrict__ norm_out,
    const Vec4* __restrict__ weight, float eps, int m, int n) {
#ifdef TP2_AR_DEVICE_ENABLED
  __shared__ float smem[TNUM];
  const int packs = n / 8;
  const int col = threadIdx.x;

  for (int row = blockIdx.x; row < m; row += gridDim.x) {
    float x[8];
    float square_sum = 0.0f;
    Vec4 w = {};
    if (col < packs) {
      const Vec4 a = ar_out[row * packs + col];
      const Vec4 r = res_in[row * packs + col];
      w = weight[col];
      float sq[8];
  #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int sh = (i & 1) * 16;
        x[i] = __uint_as_float(((a[i >> 1] >> sh) & 0xffffu) << 16) +
               __uint_as_float(((r[i >> 1] >> sh) & 0xffffu) << 16);
        sq[i] = x[i] * x[i];
      }
      square_sum = sq[0];
  #pragma unroll
      for (int i = 1; i < 8; ++i) square_sum += sq[i];
    }
    smem[threadIdx.x] = square_sum;
    __syncthreads();
  #pragma unroll
    for (int stride = TNUM / 2; stride > 32; stride >>= 1) {
      if (static_cast<int>(threadIdx.x) < stride) {
        smem[threadIdx.x] += smem[threadIdx.x + stride];
      }
      __syncthreads();
    }
    volatile float* v = smem;
    if (threadIdx.x < 32u) {
  #pragma unroll
      for (int stride = 32; stride > 0; stride >>= 1) {
        v[threadIdx.x] += v[threadIdx.x + stride];
      }
    }
    __syncthreads();
    const float denom = rsqrtf(smem[0] / static_cast<float>(n) + eps);
    // Every wave reads smem[0] before the next row overwrites it.
    __syncthreads();
    if (col < packs) {
      Vec4 res_v, out_v;
  #pragma unroll
      for (int p = 0; p < 4; ++p) {
        const float w0 = __uint_as_float((w[p] & 0xffffu) << 16);
        const float w1 = __uint_as_float(w[p] & 0xffff0000u);
        const __hip_bfloat162 r2 =
            __float22bfloat162_rn(make_float2(x[2 * p], x[2 * p + 1]));
        const __hip_bfloat162 o2 = __float22bfloat162_rn(
            make_float2(x[2 * p] * w0 * denom, x[2 * p + 1] * w1 * denom));
        uint32_t r_bits, o_bits;
        __builtin_memcpy(&r_bits, &r2, 4);
        __builtin_memcpy(&o_bits, &o2, 4);
        res_v[p] = r_bits;
        out_v[p] = o_bits;
      }
      res_out[row * packs + col] = res_v;
      norm_out[row * packs + col] = out_v;
    }
  }
#else
  __builtin_trap();
#endif
}

#define TP2_AR_CHECK(cmd)                                                \
  do {                                                                   \
    hipError_t e = (cmd);                                                \
    if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); \
  } while (0)

struct Comm {
  int rank;
  char* my_scratch = nullptr;
  BlockFlags* my_flags = nullptr;
  uint32_t* seq_ctrs = nullptr;
  char* peer_scratch = nullptr;
  BlockFlags* peer_flags = nullptr;
};

template <typename T>
T* alloc_zeroed(size_t bytes, unsigned flags) {
  void* p = nullptr;
  TP2_AR_CHECK(hipExtMallocWithFlags(&p, bytes, flags));
  TP2_AR_CHECK(hipMemset(p, 0, bytes));
  return static_cast<T*>(p);
}

}  // namespace tp2_allreduce

using tp2_allreduce::Comm;
using tp2_allreduce::Vec4;

int64_t tp2_ar_init(int64_t rank) {
  STD_TORCH_CHECK(rank == 0 || rank == 1, "rank must be 0 or 1, got ", rank);
  auto* comm = new Comm{static_cast<int>(rank)};
  // The flags are polled across XGMI, so neither buffer is cached in L2.
  comm->my_scratch = tp2_allreduce::alloc_zeroed<char>(
      tp2_allreduce::kScratchBytes, hipDeviceMallocUncached);
  comm->my_flags = tp2_allreduce::alloc_zeroed<tp2_allreduce::BlockFlags>(
      tp2_allreduce::kFlagsBytes, hipDeviceMallocUncached);
  comm->seq_ctrs = tp2_allreduce::alloc_zeroed<uint32_t>(
      tp2_allreduce::kSeqBytes, hipDeviceMallocDefault);
  return reinterpret_cast<int64_t>(comm);
}

void tp2_ar_destroy(int64_t fa) {
  auto* comm = reinterpret_cast<Comm*>(fa);
  if (comm == nullptr) return;
  if (comm->peer_scratch) (void)hipIpcCloseMemHandle(comm->peer_scratch);
  if (comm->peer_flags) (void)hipIpcCloseMemHandle(comm->peer_flags);
  (void)hipFree(comm->my_scratch);
  (void)hipFree(comm->my_flags);
  (void)hipFree(comm->seq_ctrs);
  delete comm;
}

torch::stable::Tensor tp2_ar_get_handle(int64_t fa) {
  auto* comm = reinterpret_cast<Comm*>(fa);
  hipIpcMemHandle_t h[2];
  TP2_AR_CHECK(hipIpcGetMemHandle(&h[0], comm->my_scratch));
  TP2_AR_CHECK(hipIpcGetMemHandle(&h[1], comm->my_flags));
  auto out = torch::stable::empty(
      {static_cast<int64_t>(sizeof(h))}, torch::headeronly::ScalarType::Byte,
      std::nullopt, torch::stable::Device(torch::stable::DeviceType::CPU));
  std::memcpy(out.mutable_data_ptr(), h, sizeof(h));
  return out;
}

void tp2_ar_open_handle(int64_t fa, const torch::stable::Tensor& handle) {
  auto* comm = reinterpret_cast<Comm*>(fa);
  hipIpcMemHandle_t h[2];
  STD_TORCH_CHECK(handle.numel() == sizeof(h), "bad IPC handle size");
  std::memcpy(h, handle.const_data_ptr(), sizeof(h));
  void* p = nullptr;
  TP2_AR_CHECK(hipIpcOpenMemHandle(&p, h[0], hipIpcMemLazyEnablePeerAccess));
  comm->peer_scratch = static_cast<char*>(p);
  TP2_AR_CHECK(hipIpcOpenMemHandle(&p, h[1], hipIpcMemLazyEnablePeerAccess));
  comm->peer_flags = static_cast<tp2_allreduce::BlockFlags*>(p);
}

void tp2_ar_all_reduce(int64_t fa, const torch::stable::Tensor& inp,
                       torch::stable::Tensor& out, int64_t blocks,
                       int64_t threads) {
  auto* comm = reinterpret_cast<Comm*>(fa);
  STD_TORCH_CHECK(comm->peer_scratch != nullptr, "IPC handle not opened");
  STD_TORCH_CHECK(
      inp.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
          out.scalar_type() == inp.scalar_type(),
      "tp2_ar_all_reduce takes BF16");
  STD_TORCH_CHECK(inp.numel() == out.numel() && inp.numel() % 8 == 0,
                  "numel must match and be a multiple of 8");
  STD_TORCH_CHECK(blocks > 0 && blocks <= tp2_allreduce::kMaxBlocks,
                  "blocks out of range");
  STD_TORCH_CHECK(threads == 256 || threads == 512, "threads must be 256/512");
  const torch::stable::accelerator::DeviceGuard guard(inp.get_device_index());
  const uint32_t n16 = static_cast<uint32_t>(inp.numel() / 8);
  if (n16 == 0) return;
  tp2_allreduce::ring_push_kernel<<<
      blocks, threads, 0, get_current_cuda_stream(inp.get_device_index())>>>(
      reinterpret_cast<const Vec4*>(inp.const_data_ptr()),
      reinterpret_cast<Vec4*>(out.mutable_data_ptr()), comm->peer_scratch,
      comm->my_scratch, comm->peer_flags, comm->my_flags, comm->seq_ctrs, n16,
      comm->rank);
}

void tp2_ar_add_rms_norm(torch::stable::Tensor& norm_out,
                         torch::stable::Tensor& residual_out,
                         const torch::stable::Tensor& input,
                         const torch::stable::Tensor& residual,
                         const torch::stable::Tensor& weight, double eps) {
  const int64_t n = input.size(input.dim() - 1);
  const int64_t m = input.numel() / n;
  STD_TORCH_CHECK(n % 8 == 0 && n / 8 <= 512, "unsupported hidden size ", n);
  const torch::stable::accelerator::DeviceGuard guard(input.get_device_index());
  auto stream = get_current_cuda_stream(input.get_device_index());
  const int grid = m < 256 ? static_cast<int>(m) : 256;
  if (grid == 0) return;
  auto launch = [&](auto kernel, int threads) {
    kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const Vec4*>(input.const_data_ptr()),
        reinterpret_cast<const Vec4*>(residual.const_data_ptr()),
        reinterpret_cast<Vec4*>(residual_out.mutable_data_ptr()),
        reinterpret_cast<Vec4*>(norm_out.mutable_data_ptr()),
        reinterpret_cast<const Vec4*>(weight.const_data_ptr()),
        static_cast<float>(eps), static_cast<int>(m), static_cast<int>(n));
  };
  if (n / 8 <= 256) {
    launch(tp2_allreduce::add_rms_norm_kernel<256>, 256);
  } else {
    launch(tp2_allreduce::add_rms_norm_kernel<512>, 512);
  }
}
