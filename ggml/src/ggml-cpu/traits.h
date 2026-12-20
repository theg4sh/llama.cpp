#pragma once
#include "ggml-backend-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml.h"

#ifdef __cplusplus
#    include <vector>
extern "C" {
#endif

#if defined(GGML_USE_CPU_REPACK) && defined(__AVX2__) && defined(__F16C__) && !defined(__AVX512F__)
#define GGML_REPACK_Q4_0_GROUPED
#if defined(__gnu_linux__) && defined(__x86_64__)
#define GGML_REPACK_NUMA_EXPERTS
int  ggml_cpu_expert_nodes(void);
int  ggml_cpu_first_expert_node(void);
bool ggml_cpu_numa_probe(int first, int nodes);
#endif
bool ggml_cpu_can_pair_projections(const struct ggml_tensor * a, const struct ggml_tensor * b);
void ggml_cpu_compute_paired_projections(const struct ggml_compute_params * params, struct ggml_tensor * a, struct ggml_tensor * b);
#endif

// return true if op part of extra "accelerator"
bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op);
bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size);

#if defined(__gnu_linux__) && defined(__x86_64__)
#define GGML_CPU_HAVE_MOE_AFFINITY
bool ggml_cpu_moe_cores(int * cpus, int n_threads);
#endif

#ifdef __cplusplus
}

namespace ggml::cpu {
// register in tensor->extra
class tensor_traits {
  public:
    virtual ~tensor_traits();
    virtual bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size)        = 0;
    virtual bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) = 0;
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct ggml_tensor * op)                   = 0;
};
}  // namespace ggml::cpu

// implemented in ggml-cpu.cpp.
std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types();

#endif
