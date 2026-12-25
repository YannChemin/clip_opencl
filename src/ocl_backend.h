/* SPDX-License-Identifier: Unlicense */

#ifndef CLIPCL_OCL_BACKEND_H
#define CLIPCL_OCL_BACKEND_H

/* Target the OpenCL 1.2 API, the common denominator of PoCL, Mesa
 * rusticl/Clover and the discrete GPU vendor ICDs. */
#undef CL_TARGET_OPENCL_VERSION
#define CL_TARGET_OPENCL_VERSION 120
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS

#include <CL/cl.h>

#include <stddef.h>

/* Device profiles (profile= option). They choose the buffer strategy
 * and the GEMM kernels:
 * - cpu:  host-memory device (PoCL): mapped buffers, GEMM kernels
 *         without local memory, vectorised along the contiguous axis.
 * - igpu: GPU sharing host memory: transfers by mapping instead of
 *         copying; the driver places the buffers.
 * - dgpu: GPU with its own memory on internal PCIe: device buffers.
 * - egpu: GPU behind a slow link (Thunderbolt, PoCL-Remote): device
 *         buffers, transfers through a pinned staging buffer. */
enum ocl_arch { OCL_ARCH_CPU, OCL_ARCH_IGPU, OCL_ARCH_DGPU, OCL_ARCH_EGPU };

struct ocl_backend {
    cl_platform_id platform;
    cl_device_id device;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_program program_h; /* GEMMs with half-precision B (precision=fp16). */
    char device_name[256];
    char platform_name[256];
    cl_ulong max_alloc;
    cl_ulong global_mem;
    int is_gpu;
    int unified;    /* CL_DEVICE_HOST_UNIFIED_MEMORY. */
    int arch;       /* enum ocl_arch. */
    int fp16w;      /* Weight matrices stored as half. */
    int profile;    /* Per-kernel timing (CLIPCL_PROFILE_KERNELS). */
    cl_mem staging; /* Pinned staging buffer (egpu). */
    void *staging_ptr;
    size_t staging_size;
    /* Registries of half-precision buffers and of the kernels allowed
     * to read them (a handful of kernels, a few hundred weight
     * buffers). */
    cl_mem *half_bufs;
    int n_half_bufs, cap_half_bufs;
    cl_kernel half_kernels[16];
    int n_half_kernels;
    /* Every buffer of ocl_alloc not yet released, with the number of the
     * public call that made it: a call that fails releases its own. */
    struct ocl_live {
        cl_mem m;
        unsigned long call;
    } *live;
    int n_live, cap_live;
    unsigned long call;
};

/* Select a device and build the embedded kernels.
 *
 * sel is NULL (the first GPU whose platform builds the kernels, else the
 * first other device that does), "P:D" platform and device indices, or a
 * case-insensitive substring of the platform or device name. arch is an
 * enum ocl_arch, or -1 to detect it; fp16w stores the weight matrices as
 * half (arithmetic stays in float). *why receives the reason for the
 * profile.
 *
 * Returns 0 on success, or -1 with err set when no device is found or
 * the kernels do not build on any candidate (a device that builds the
 * fp32 program but not the half one is skipped when fp16w is set): the
 * caller reports it (loudly when a profile was forced) or skips. There
 * is no non-OpenCL fallback. */
int ocl_init(struct ocl_backend *ocl, const char *sel, int arch, int fp16w,
             const char **why, char *err, size_t errsz);

/* Profile detected for a device, with the reason. */
int ocl_detect_arch(cl_device_id dev, const char **why);

const char *ocl_arch_name(int arch);

/* Upload a weight matrix of count floats used only as GEMM operand B:
 * stored as half with precision=fp16 (pth_f32_to_f16), else as float. */
cl_mem ocl_upload_weight(struct ocl_backend *ocl, const float *src,
                         size_t count, const char *what);

/* Non-zero when m holds half-precision weights. */
int ocl_is_half(struct ocl_backend *ocl, cl_mem m);

/* Kernels allowed to receive half-precision buffers. */
void ocl_allow_half(struct ocl_backend *ocl, cl_kernel k);

/* clSetKernelArg, refusing a half-precision buffer for a kernel that
 * reads float (an internal error, fatal). */
void ocl_setarg(struct ocl_backend *ocl, cl_kernel k, cl_uint i, size_t size,
                const void *v, const char *what);

void ocl_free(struct ocl_backend *ocl);

/* Human-readable name of an OpenCL error code. */
const char *ocl_errstr(cl_int err);

/* Fatal error helper: reports with a message naming the failed call. */
void ocl_check(cl_int err, const char *what);

/* Allocate a device buffer of n bytes, fatal on failure. */
cl_mem ocl_alloc(struct ocl_backend *ocl, size_t n, const char *what);

/* Allocate and fill a device buffer from host memory. */
cl_mem ocl_upload(struct ocl_backend *ocl, const void *src, size_t n,
                  const char *what);

void ocl_write(struct ocl_backend *ocl, cl_mem dst, size_t off, const void *src,
               size_t n);
void ocl_read(struct ocl_backend *ocl, cl_mem src, size_t off, void *dst,
              size_t n);

cl_kernel ocl_kernel(struct ocl_backend *ocl, const char *name);

/* Kernel from the half-precision GEMM program (precision=fp16). */
cl_kernel ocl_kernel_h(struct ocl_backend *ocl, const char *name);

void ocl_release(struct ocl_backend *ocl, cl_mem *m);

/* Release every buffer the current call (ocl->call) allocated and did not
 * release. No structure that stays in use may still point to one. */
void ocl_release_call(struct ocl_backend *ocl);

/* Keep a buffer whatever becomes of the call that made it. */
void ocl_keep(struct ocl_backend *ocl, cl_mem m);

#endif /* CLIPCL_OCL_BACKEND_H */