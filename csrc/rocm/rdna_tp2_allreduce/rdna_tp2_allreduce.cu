// BF16 all-reduce and all-gather for two gfx1201 GPUs through host memory.
//
// Both ranks map one host buffer that holds two inboxes, each with two
// alternating slots so a peer cannot overwrite unread data. Every wave writes
// its 512-byte stripe into the peer's inbox and publishes an epoch and a
// checksum for it; the peer polls until the stripe matches. The epoch lives in
// device memory and advances on the device, so the kernels replay in graphs.
// Both ranks add in rank order, so they return the same bits.

#include "torch_utils.h"

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <optional>
#include <type_traits>

#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || \
    defined(__gfx1201__)
  #define RDNA_TP2_AR_DEVICE_ENABLED 1
#endif

namespace rdna_tp2_allreduce {

using Vec = uint32_t __attribute__((ext_vector_type(4)));
// 16-byte vectors per slot: 512 KiB messages.
constexpr uint32_t kSlotVecs = (512 * 1024) / 16;

struct Slot {
  Vec data[kSlotVecs];
  uint64_t tag[kSlotVecs / 32];
  uint32_t wake;
};

struct Inbox {
  Slot slot[2];
};

struct State {
  uint32_t next, done;
  uint64_t epoch;
};

#ifdef RDNA_TP2_AR_DEVICE_ENABLED

__device__ uint64_t checksum(Vec x, uint64_t epoch) {
  uint32_t v = x[0] ^ __builtin_rotateleft32(x[1], 7) ^
               __builtin_rotateleft32(x[2], 15) ^
               __builtin_rotateleft32(x[3], 23);
  v *= threadIdx.x * 2 + 1;
  #pragma unroll
  for (int j = 1; j < 32; j *= 2) v += __shfl_xor(v, j);
  return (epoch << 32) | (v ^ (epoch >> 32));
}

__device__ Vec sum(Vec a, Vec b) {
  Vec y;
  #pragma unroll
  for (int j = 0; j < 4; j++) {
    uint32_t av = a[j], bv = b[j];
    float2 x = __bfloat1622float2(*reinterpret_cast<__hip_bfloat162*>(&av));
    float2 z = __bfloat1622float2(*reinterpret_cast<__hip_bfloat162*>(&bv));
    auto r = __float22bfloat162_rn(make_float2(x.x + z.x, x.y + z.y));
    y[j] = *reinterpret_cast<uint32_t*>(&r);
  }
  return y;
}

// Sends `count` vectors (the first `first` from `in`, the rest from `rest`)
// and waits for the peer's. Gather writes rows of `width` vectors per rank
// side by side in rank order; otherwise the sum lands at `out`.
template <int Threads, int U, bool Gather>
__global__ void exchange(Vec* out, const Vec* in, const Vec* rest,
                         uint32_t first, uint32_t count, uint32_t width,
                         Inbox* inbox, Inbox* dest, State* s, int rank) {
  __shared__ uint32_t ticket;
  uint32_t tid = threadIdx.x;
  uint64_t epoch = s->epoch + 1;
  Slot& tx = dest->slot[epoch & 1];
  Slot& rx = inbox->slot[epoch & 1];
  if (tid == 0) {
    if (!blockIdx.x)
      __hip_atomic_store(&dest->slot[0].wake, uint32_t(epoch), __ATOMIC_RELAXED,
                         __HIP_MEMORY_SCOPE_SYSTEM);
    // Tickets in arrival order avoid circular residency waits.
    ticket = atomicInc(&s->next, gridDim.x - 1);
  }
  __syncthreads();
  uint32_t base = ticket * Threads * U + tid;
  Vec local[U];
  #pragma unroll
  for (int j = 0; j < U; j++) {
    uint32_t i = base + j * Threads;
    local[j] = Vec{};
    if (i < count) {
      local[j] = i < first ? in[i] : rest[i - first];
      __builtin_nontemporal_store(local[j], tx.data + i);
    }
  }
  // Every wave drains its own stores before publishing the check word.
  asm volatile("s_wait_storecnt 0" ::: "memory");
  __builtin_amdgcn_s_barrier();
  #pragma unroll
  for (int j = 0; j < U; j++) {
    uint32_t i = base + j * Threads;
    uint64_t tag = checksum(local[j], epoch);
    if (i < count && tid % 32 == 0)
      __hip_atomic_store(tx.tag + i / 32, tag, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_SYSTEM);
  }
  #pragma unroll
  for (int j = 0; j < U; j++) {
    uint32_t i = base + j * Threads;
    if ((i & ~31u) >= count) continue;
    Vec peer;
    for (uint32_t spins = 0;; spins++) {
      uint64_t tag = __hip_atomic_load(rx.tag + i / 32, __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
      tag = __shfl(tag, 0);
      peer = i < count ? *(volatile Vec*)(rx.data + i) : Vec{};
      if (tag == checksum(peer, epoch)) break;
      if (spins >= (1u << 24)) {
        if (tid % 32 == 0)
          printf("RDNA TP2 exchange timeout rank %d epoch %llu stripe %u\n",
                 rank, (unsigned long long)epoch, i / 32);
        __builtin_trap();
      }
      __builtin_amdgcn_s_sleep(1);
    }
    if (i >= count) continue;
    if constexpr (Gather) {
      Vec* row = out + i + i / width * width;
      row[rank * width] = local[j];
      row[(1 - rank) * width] = peer;
    } else {
      out[i] = rank ? sum(peer, local[j]) : sum(local[j], peer);
    }
  }
  __syncthreads();
  if (tid == 0 && atomicInc(&s->done, gridDim.x - 1) == gridDim.x - 1)
    s->epoch = epoch;
}

#else

template <int Threads, int U, bool Gather>
__global__ void exchange(Vec*, const Vec*, const Vec*, uint32_t, uint32_t,
                         uint32_t, Inbox*, Inbox*, State*, int) {}

#endif  // RDNA_TP2_AR_DEVICE_ENABLED

template <bool Gather>
void launch(Vec* out, const Vec* in, const Vec* rest, uint32_t first,
            uint32_t n, uint32_t width, Inbox* inbox, Inbox* dest, State* s,
            int rank, hipStream_t stream) {
  auto run = [&](auto threads, auto unroll) {
    constexpr int T = decltype(threads)::value, U = decltype(unroll)::value;
    exchange<T, U, Gather><<<(n + T * U - 1) / (T * U), T, 0, stream>>>(
        out, in, rest, first, n, width, inbox, dest, s, rank);
  };
  if (n <= 4096)
    run(std::integral_constant<int, 128>{}, std::integral_constant<int, 1>{});
  else if (n <= 16384)
    run(std::integral_constant<int, 256>{}, std::integral_constant<int, 2>{});
  else
    run(std::integral_constant<int, 256>{}, std::integral_constant<int, 4>{});
}

struct Mailbox {
  Inbox* inbox;
  Inbox* dest;
  State* state;
};

Mailbox mailbox(torch::stable::Tensor& shared, torch::stable::Tensor& state,
                int64_t rank) {
  STD_TORCH_CHECK(rank == 0 || rank == 1, "rank must be 0 or 1, got ", rank);
  STD_TORCH_CHECK(shared.is_cuda() && shared.numel() * shared.element_size() ==
                                          int64_t(2 * sizeof(Inbox)),
                  "shared buffer must hold two inboxes");
  STD_TORCH_CHECK(state.is_cuda() && state.numel() * state.element_size() >=
                                         int64_t(sizeof(State)),
                  "state is too small");
  auto* boxes = reinterpret_cast<Inbox*>(shared.mutable_data_ptr());
  return {boxes + rank, boxes + 1 - rank,
          reinterpret_cast<State*>(state.mutable_data_ptr())};
}

void check_vectors(const torch::stable::Tensor& t) {
  int64_t nbytes = t.numel() * t.element_size();
  STD_TORCH_CHECK(
      t.is_cuda() && t.is_contiguous() && nbytes % 16 == 0 &&
          reinterpret_cast<uintptr_t>(t.const_data_ptr()) % 16 == 0,
      "expected a contiguous, 16-byte aligned tensor of whole 16-byte vectors");
}

}  // namespace rdna_tp2_allreduce

int64_t rdna_tp2_ar_buffer_bytes() {
  return 2 * sizeof(rdna_tp2_allreduce::Inbox);
}

void rdna_tp2_ar_all_reduce(torch::stable::Tensor& out,
                            const torch::stable::Tensor& inp,
                            const std::optional<torch::stable::Tensor>& rest,
                            torch::stable::Tensor& shared,
                            torch::stable::Tensor& state, int64_t rank) {
  using namespace rdna_tp2_allreduce;
  const torch::stable::Tensor& tail = rest.has_value() ? *rest : inp;
  check_vectors(out);
  check_vectors(inp);
  check_vectors(tail);
  STD_TORCH_CHECK(
      inp.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
          tail.scalar_type() == inp.scalar_type() &&
          out.scalar_type() == inp.scalar_type(),
      "all-reduce takes BF16");
  uint32_t first = inp.numel() / 8;
  uint32_t n = out.numel() / 8;
  STD_TORCH_CHECK(n == (rest.has_value() ? first + tail.numel() / 8 : first),
                  "out must hold the inputs end to end");
  STD_TORCH_CHECK(n > 0 && n <= kSlotVecs, "all-reduce takes 1 to ", kSlotVecs,
                  " vectors, got ", n);
  Mailbox box = mailbox(shared, state, rank);
  const torch::stable::accelerator::DeviceGuard guard(inp.get_device_index());
  launch<false>(reinterpret_cast<Vec*>(out.mutable_data_ptr()),
                reinterpret_cast<const Vec*>(inp.const_data_ptr()),
                reinterpret_cast<const Vec*>(tail.const_data_ptr()), first, n,
                1, box.inbox, box.dest, box.state, rank,
                get_current_cuda_stream(inp.get_device_index()));
}

void rdna_tp2_ar_all_gather(torch::stable::Tensor& out,
                            const torch::stable::Tensor& inp, int64_t width,
                            torch::stable::Tensor& shared,
                            torch::stable::Tensor& state, int64_t rank) {
  using namespace rdna_tp2_allreduce;
  check_vectors(out);
  check_vectors(inp);
  int64_t n = inp.numel() * inp.element_size() / 16;
  STD_TORCH_CHECK(out.numel() * out.element_size() == 32 * n,
                  "out must hold both ranks' inputs");
  STD_TORCH_CHECK(n > 0 && n <= kSlotVecs && width > 0 && n % width == 0,
                  "all-gather takes 1 to ", kSlotVecs,
                  " vectors in whole rows, got ", n);
  Mailbox box = mailbox(shared, state, rank);
  const torch::stable::accelerator::DeviceGuard guard(inp.get_device_index());
  launch<true>(reinterpret_cast<Vec*>(out.mutable_data_ptr()),
               reinterpret_cast<const Vec*>(inp.const_data_ptr()),
               reinterpret_cast<const Vec*>(inp.const_data_ptr()), n, n, width,
               box.inbox, box.dest, box.state, rank,
               get_current_cuda_stream(inp.get_device_index()));
}
