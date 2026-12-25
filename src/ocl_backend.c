/* SPDX-License-Identifier: Unlicense
 * ocl_backend.c — OpenCL platform/device selection, program build and
 * buffer helpers, following sam3_opencl/src/ocl_backend.c (same author,
 * Unlicense). Differences from that lineage: the half-precision buffer
 * and kernel registries live in the struct instead of file scope (no
 * global state), weight conversion reuses pth_f32_to_f16, and device
 * selection failures are returned through an error buffer instead of
 * aborting, so tests skip and the command line reports loudly.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "compat.h"
#include "pth_loader.h"

#include "ocl_backend.h"

/* kernels.cl, turned into a string literal at build time. */
#include "kernels_cl.h"
static const char *clipcl_kernel_source = kernels_cl;

const char *ocl_errstr(cl_int err)
{
    switch (err) {
    case CL_SUCCESS:
        return "CL_SUCCESS";
    case CL_DEVICE_NOT_FOUND:
        return "CL_DEVICE_NOT_FOUND";
    case CL_MEM_OBJECT_ALLOCATION_FAILURE:
        return "CL_MEM_OBJECT_ALLOCATION_FAILURE";
    case CL_OUT_OF_RESOURCES:
        return "CL_OUT_OF_RESOURCES";
    case CL_OUT_OF_HOST_MEMORY:
        return "CL_OUT_OF_HOST_MEMORY";
    case CL_BUILD_PROGRAM_FAILURE:
        return "CL_BUILD_PROGRAM_FAILURE";
    case CL_INVALID_VALUE:
        return "CL_INVALID_VALUE";
    case CL_INVALID_BUFFER_SIZE:
        return "CL_INVALID_BUFFER_SIZE";
    case CL_INVALID_KERNEL_NAME:
        return "CL_INVALID_KERNEL_NAME";
    case CL_INVALID_KERNEL_ARGS:
        return "CL_INVALID_KERNEL_ARGS";
    case CL_INVALID_ARG_INDEX:
        return "CL_INVALID_ARG_INDEX";
    case CL_INVALID_ARG_VALUE:
        return "CL_INVALID_ARG_VALUE";
    case CL_INVALID_ARG_SIZE:
        return "CL_INVALID_ARG_SIZE";
    case CL_INVALID_WORK_GROUP_SIZE:
        return "CL_INVALID_WORK_GROUP_SIZE";
    case CL_INVALID_WORK_ITEM_SIZE:
        return "CL_INVALID_WORK_ITEM_SIZE";
    case CL_INVALID_GLOBAL_WORK_SIZE:
        return "CL_INVALID_GLOBAL_WORK_SIZE";
    case CL_INVALID_MEM_OBJECT:
        return "CL_INVALID_MEM_OBJECT";
    case CL_INVALID_COMMAND_QUEUE:
        return "CL_INVALID_COMMAND_QUEUE";
    default:
        return "unknown OpenCL error";
    }
}

void ocl_check(cl_int err, const char *what)
{
    if (err != CL_SUCCESS)
        G_fatal_error(_("OpenCL: %s failed: %s (%d)"), what, ocl_errstr(err),
                      err);
}

static int contains_nocase(const char *hay, const char *needle)
{
    size_t n = strlen(needle), i, j;

    for (i = 0; hay[i]; i++) {
        for (j = 0; j < n && hay[i + j]; j++)
            if (tolower((unsigned char)hay[i + j]) !=
                tolower((unsigned char)needle[j]))
                break;
        if (j == n)
            return 1;
    }
    return n == 0;
}

struct candidate {
    cl_platform_id platform;
    cl_device_id device;
    cl_device_type type;
};

/* Candidate devices for a selector, in the order they are tried: "P:D"
 * names one device; a name substring every device whose platform or
 * device name contains it ("pocl" also matches PoCL's platform name);
 * an empty selector every GPU, then every other device. With prefer_cpu
 * the CPU devices are moved to the front (stable), so a forced cpu
 * profile lands on a CPU device even when a GPU is also present. */
static int list_candidates(const char *sel, int prefer_cpu,
                           struct candidate *out, int max)
{
    cl_platform_id platforms[16];
    cl_uint np = 0, p, d;
    int n = 0, pi, di, pass;

    if (clGetPlatformIDs(16, platforms, &np) != CL_SUCCESS)
        return 0;
    if (sel && sscanf(sel, "%d:%d", &pi, &di) == 2) {
        cl_device_id devices[16];
        cl_uint nd = 0;

        if (pi < 0 || (cl_uint)pi >= np ||
            clGetDeviceIDs(platforms[pi], CL_DEVICE_TYPE_ALL, 16, devices,
                           &nd) != CL_SUCCESS ||
            di < 0 || (cl_uint)di >= nd)
            return 0;
        out[0].platform = platforms[pi];
        out[0].device = devices[di];
        return 1;
    }
    for (pass = 0; pass < 2; pass++) {
        for (p = 0; p < np; p++) {
            cl_device_id devices[16];
            cl_uint nd = 0;
            char pname[256] = "";

            clGetPlatformInfo(platforms[p], CL_PLATFORM_NAME, sizeof(pname),
                              pname, NULL);
            if (clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, 16, devices,
                               &nd) != CL_SUCCESS)
                continue;
            for (d = 0; d < nd && n < max; d++) {
                char dname[256] = "";
                cl_device_type type = 0;

                clGetDeviceInfo(devices[d], CL_DEVICE_NAME, sizeof(dname),
                                dname, NULL);
                clGetDeviceInfo(devices[d], CL_DEVICE_TYPE, sizeof(type), &type,
                                NULL);
                if (sel) {
                    if (pass == 1 ||
                        !(contains_nocase(pname, sel) ||
                          contains_nocase(dname, sel) ||
                          (strcasecmp(sel, "pocl") == 0 &&
                           contains_nocase(pname, "Portable Computing"))))
                        continue;
                }
                else if ((pass == 0) != ((type & CL_DEVICE_TYPE_GPU) != 0))
                    continue;
                out[n].platform = platforms[p];
                out[n].device = devices[d];
                out[n++].type = type;
            }
        }
    }
    if (prefer_cpu && n > 1) {
        /* Stable-partition the CPU devices to the front so a forced cpu
         * profile lands on a CPU device even when a GPU is present, while
         * GPU stays the default for every other profile. The relative
         * order of the CPU devices is preserved; with no CPU device the
         * list is untouched and the GPU candidates keep their order. */
        int w = 0, r;
        for (r = 0; r < n; r++)
            if (out[r].type & CL_DEVICE_TYPE_CPU) {
                if (w != r) {
                    struct candidate tmp = out[w];
                    out[w] = out[r];
                    out[r] = tmp;
                }
                w++;
            }
    }
    return n;
}

/* Set up context, queue and program on one device. Returns 1 and fills
 * log (if not NULL) when the kernels do not build there; with fp16w, a
 * device that builds the fp32 program but not the half one is refused
 * too (the precision was asked for, silently dropping it would lie). */
static int try_device(struct ocl_backend *ocl, const struct candidate *c,
                      char **log)
{
    const char *src = clipcl_kernel_source;
    size_t len = strlen(src);
    char version[128];
    const char *opts;
    char opts_h[160];
    cl_device_type type;
    cl_bool unified;
    cl_int err;

    ocl->platform = c->platform;
    ocl->device = c->device;
    clGetPlatformInfo(c->platform, CL_PLATFORM_NAME, sizeof(ocl->platform_name),
                      ocl->platform_name, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_NAME, sizeof(ocl->device_name),
                    ocl->device_name, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(cl_ulong),
                    &ocl->max_alloc, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(cl_ulong),
                    &ocl->global_mem, NULL);
    clGetDeviceInfo(c->device, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    ocl->is_gpu = (type & CL_DEVICE_TYPE_GPU) != 0;
    unified = CL_FALSE;
    clGetDeviceInfo(c->device, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    ocl->unified = unified == CL_TRUE;

    /* The kernels are OpenCL C 1.1; request 1.2 where available. */
    version[0] = '\0';
    clGetDeviceInfo(c->device, CL_DEVICE_OPENCL_C_VERSION, sizeof(version),
                    version, NULL);
    opts = strncmp(version, "OpenCL C 1.1", 12) == 0 ||
                   strncmp(version, "OpenCL C 1.0", 12) == 0
               ? "-cl-std=CL1.1 -cl-mad-enable"
               : "-cl-std=CL1.2 -cl-mad-enable";

    ocl->context = clCreateContext(NULL, 1, &c->device, NULL, NULL, &err);
    ocl_check(err, "clCreateContext");
    /* CLIPCL_PROFILE_KERNELS=1 times every kernel. */
    ocl->profile = getenv("CLIPCL_PROFILE_KERNELS") &&
                   *getenv("CLIPCL_PROFILE_KERNELS") &&
                   strcmp(getenv("CLIPCL_PROFILE_KERNELS"), "0") != 0;
    ocl->queue = clCreateCommandQueue(
        ocl->context, c->device, ocl->profile ? CL_QUEUE_PROFILING_ENABLE : 0,
        &err);
    ocl_check(err, "clCreateCommandQueue");
    ocl->program = clCreateProgramWithSource(ocl->context, 1, &src, &len, &err);
    ocl_check(err, "clCreateProgramWithSource");

    err = clBuildProgram(ocl->program, 1, &c->device, opts, NULL, NULL);
    if (err == CL_SUCCESS && ocl->fp16w) {
        /* Second program: only the GEMMs, with operand B in half. */
        int hok = 1;

        snprintf(opts_h, sizeof(opts_h), "%s -DCLIPCL_BHALF -DCLIPCL_GEMM_ONLY",
                 opts);
        ocl->program_h =
            clCreateProgramWithSource(ocl->context, 1, &src, &len, &err);
        ocl_check(err, "clCreateProgramWithSource (half)");
        err = clBuildProgram(ocl->program_h, 1, &c->device, opts_h, NULL, NULL);
        if (err != CL_SUCCESS) {
            size_t loglen = 0;

            if (log) {
                clGetProgramBuildInfo(ocl->program_h, c->device,
                                      CL_PROGRAM_BUILD_LOG, 0, NULL, &loglen);
                *log = G_malloc(loglen + 1);
                clGetProgramBuildInfo(ocl->program_h, c->device,
                                      CL_PROGRAM_BUILD_LOG, loglen, *log, NULL);
                (*log)[loglen] = '\0';
            }
            clReleaseProgram(ocl->program_h);
            ocl->program_h = NULL;
            hok = 0;
        }
        if (!hok) {
            clReleaseProgram(ocl->program);
            clReleaseCommandQueue(ocl->queue);
            clReleaseContext(ocl->context);
            ocl->program = NULL;
            ocl->queue = NULL;
            ocl->context = NULL;
            return 0;
        }
    }
    if (err == CL_SUCCESS)
        return 1;

    if (log) {
        size_t loglen = 0;

        clGetProgramBuildInfo(ocl->program, c->device, CL_PROGRAM_BUILD_LOG, 0,
                              NULL, &loglen);
        *log = G_malloc(loglen + 1);
        clGetProgramBuildInfo(ocl->program, c->device, CL_PROGRAM_BUILD_LOG,
                              loglen, *log, NULL);
        (*log)[loglen] = '\0';
    }
    clReleaseProgram(ocl->program);
    clReleaseCommandQueue(ocl->queue);
    clReleaseContext(ocl->context);
    ocl->program = NULL;
    ocl->queue = NULL;
    ocl->context = NULL;
    return 0;
}

const char *ocl_arch_name(int arch)
{
    static const char *names[] = {"cpu", "igpu", "dgpu", "egpu"};

    return arch >= 0 && arch <= OCL_ARCH_EGPU ? names[arch] : "?";
}

#ifndef CL_DEVICE_PCI_BUS_INFO_KHR
#define CL_DEVICE_PCI_BUS_INFO_KHR 0x410F
#endif
#ifndef CL_DEVICE_PCI_BUS_ID_NV
#define CL_DEVICE_PCI_BUS_ID_NV 0x4008
#define CL_DEVICE_PCI_SLOT_ID_NV 0x4009
#endif

/* Non-zero when Linux marks the device's PCI function as removable
 * (Thunderbolt / USB4 eGPU). The PCI address comes from
 * cl_khr_pci_bus_info, or from the NVIDIA query; 0 when unknown. */
static int pci_removable(const struct ocl_backend *ocl)
{
    struct {
        cl_uint domain, bus, device, function;
    } pci;
    char path[96], buf[32];
    cl_uint nv_bus, nv_slot;
    FILE *f;
    int r = 0;

    if (clGetDeviceInfo(ocl->device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(pci),
                        &pci, NULL) != CL_SUCCESS) {
        if (clGetDeviceInfo(ocl->device, CL_DEVICE_PCI_BUS_ID_NV,
                            sizeof(nv_bus), &nv_bus, NULL) != CL_SUCCESS ||
            clGetDeviceInfo(ocl->device, CL_DEVICE_PCI_SLOT_ID_NV,
                            sizeof(nv_slot), &nv_slot, NULL) != CL_SUCCESS)
            return 0;
        pci.domain = 0;
        pci.bus = nv_bus;
        pci.device = nv_slot >> 3;
        pci.function = nv_slot & 7;
    }
    snprintf(path, sizeof(path),
             "/sys/bus/pci/devices/%04x:%02x:%02x.%x/removable", pci.domain,
             pci.bus, pci.device, pci.function);
    f = fopen(path, "r");
    if (!f)
        return 0;
    if (fgets(buf, sizeof(buf), f))
        r = strncmp(buf, "removable", 9) == 0;
    fclose(f);
    return r;
}

/* Profile detected from the device properties, with the reason. */
int ocl_detect_arch(cl_device_id dev, const char **why)
{
    struct ocl_backend probe;
    cl_device_type type = 0;
    cl_bool unified = CL_FALSE;

    memset(&probe, 0, sizeof(probe));
    probe.device = dev;
    clGetDeviceInfo(dev, CL_DEVICE_TYPE, sizeof(type), &type, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified),
                    &unified, NULL);
    if (!(type & CL_DEVICE_TYPE_GPU)) {
        *why = _("CPU device");
        return OCL_ARCH_CPU;
    }
    if (unified == CL_TRUE) {
        *why = _("GPU sharing host memory");
        return OCL_ARCH_IGPU;
    }
    if (pci_removable(&probe)) {
        *why = _("GPU on a removable PCI link (Thunderbolt/USB4)");
        return OCL_ARCH_EGPU;
    }
    *why = _("GPU with its own memory");
    return OCL_ARCH_DGPU;
}

int ocl_init(struct ocl_backend *ocl, const char *sel, int arch, int fp16w,
             const char **why, char *err, size_t errsz)
{
    struct candidate cand[32];
    char *log = NULL;
    int n, i, prefer_cpu;

    memset(ocl, 0, sizeof(*ocl));
    if (sel && !*sel)
        sel = NULL;
    ocl->fp16w = fp16w;
    /* A forced cpu profile means "run on the CPU": prefer a CPU device
     * when the caller did not name one, rather than the first GPU that
     * happens to build. GPU stays the default for every other profile,
     * and on a machine without a GPU this changes nothing (the CPU
     * device is already the only candidate). */
    prefer_cpu = (arch == OCL_ARCH_CPU);
    n = list_candidates(sel, prefer_cpu, cand, 32);
    if (n == 0) {
        if (err && errsz)
            snprintf(err, errsz,
                     "no OpenCL device%s (install an ICD such as "
                     "intel-opencl-icd, mesa-opencl-icd or pocl-opencl-icd)",
                     sel ? " matching the selection" : " found");
        return -1;
    }

    /* The same GPU can be exposed by several platforms (e.g. Mesa Clover
     * and rusticl) of which only some compile the kernels: take the
     * first one that does. */
    for (i = 0; i < n; i++) {
        free(log);
        log = NULL;
        if (try_device(ocl, &cand[i], &log))
            break;
    }
    if (i == n) {
        if (err && errsz)
            snprintf(err, errsz,
                     "OpenCL: kernel build failed on every candidate "
                     "device; last build log: %.380s",
                     log ? log : "");
        free(log);
        return -1;
    }
    free(log);

    if (arch < 0)
        ocl->arch = ocl_detect_arch(ocl->device, why);
    else {
        ocl->arch = arch;
        *why = _("forced");
    }
    return 0;
}

void ocl_free(struct ocl_backend *ocl)
{
    if (ocl->staging) {
        clEnqueueUnmapMemObject(ocl->queue, ocl->staging, ocl->staging_ptr, 0,
                                NULL, NULL);
        clFinish(ocl->queue);
        clReleaseMemObject(ocl->staging);
    }
    G_free(ocl->half_bufs);
    G_free(ocl->live);
    if (ocl->program_h)
        clReleaseProgram(ocl->program_h);
    if (ocl->program)
        clReleaseProgram(ocl->program);
    if (ocl->queue)
        clReleaseCommandQueue(ocl->queue);
    if (ocl->context)
        clReleaseContext(ocl->context);
    memset(ocl, 0, sizeof(*ocl));
}

cl_mem ocl_alloc(struct ocl_backend *ocl, size_t n, const char *what)
{
    cl_int err;
    cl_mem m;

    if (n == 0)
        n = 4;
    /* Room to record the buffer first: nothing can fail after it exists. */
    if (ocl->n_live == ocl->cap_live) {
        int cap = ocl->cap_live ? 2 * ocl->cap_live : 1024;

        ocl->live = G_realloc(ocl->live, cap * sizeof(*ocl->live));
        ocl->cap_live = cap;
    }
    if (n > ocl->max_alloc)
        G_fatal_error(
            _("OpenCL: buffer <%s> needs %lu MiB, more than the device "
              "maximum allocation of %lu MiB"),
            what, (unsigned long)(n >> 20),
            (unsigned long)(ocl->max_alloc >> 20));
    /* A CPU device gets buffers in host memory. On an integrated GPU the
     * driver places them: host-allocated buffers made Intel's kernels
     * about 15 % slower; transfers are mapped instead (ocl_write). */
    m = clCreateBuffer(
        ocl->context,
        CL_MEM_READ_WRITE |
            (ocl->arch == OCL_ARCH_CPU ? CL_MEM_ALLOC_HOST_PTR : 0),
        n, NULL, &err);
    if (err != CL_SUCCESS)
        G_fatal_error(_("OpenCL: allocating %lu MiB for <%s> failed: %s"),
                      (unsigned long)((n + (1 << 20) - 1) >> 20), what,
                      ocl_errstr(err));
    ocl->live[ocl->n_live].m = m;
    ocl->live[ocl->n_live++].call = ocl->call;
    return m;
}

cl_mem ocl_upload(struct ocl_backend *ocl, const void *src, size_t n,
                  const char *what)
{
    cl_mem m = ocl_alloc(ocl, n, what);

    ocl_write(ocl, m, 0, src, n);
    return m;
}

/* Transfers of at least this size go through the pinned staging buffer
 * on an eGPU. */
#define STAGING_MIN (64 << 10)

/* Pinned host buffer of at least n bytes, kept mapped (egpu). */
static void *staging(struct ocl_backend *ocl, size_t n)
{
    cl_int err;

    if (n <= ocl->staging_size)
        return ocl->staging_ptr;
    if (ocl->staging) {
        clEnqueueUnmapMemObject(ocl->queue, ocl->staging, ocl->staging_ptr, 0,
                                NULL, NULL);
        clFinish(ocl->queue);
        clReleaseMemObject(ocl->staging);
        /* Nothing dangling if what follows fails. */
        ocl->staging = NULL;
        ocl->staging_ptr = NULL;
        ocl->staging_size = 0;
    }
    ocl->staging = clCreateBuffer(
        ocl->context, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR, n, NULL, &err);
    if (err != CL_SUCCESS)
        ocl->staging = NULL;
    ocl_check(err, "clCreateBuffer (staging)");
    ocl->staging_ptr = clEnqueueMapBuffer(ocl->queue, ocl->staging, CL_TRUE,
                                          CL_MAP_READ | CL_MAP_WRITE, 0, n, 0,
                                          NULL, NULL, &err);
    if (err != CL_SUCCESS) {
        clReleaseMemObject(ocl->staging);
        ocl->staging = NULL;
        ocl->staging_ptr = NULL;
    }
    ocl_check(err, "clEnqueueMapBuffer (staging)");
    ocl->staging_size = n;
    return ocl->staging_ptr;
}

void ocl_write(struct ocl_backend *ocl, cl_mem dst, size_t off, const void *src,
               size_t n)
{
    cl_int err;
    void *p;

    if (ocl->arch == OCL_ARCH_CPU || ocl->arch == OCL_ARCH_IGPU) {
        /* Defensive serialization (P9): an intermittent read-back bug
         * made test_api index by garbage once on the cpu profile. The
         * obvious theory — PoCL handing a host-pointer map back before
         * pending kernel writes land — did not reproduce in isolation
         * (PoCL 6.0 ordered 300 rounds of async fill -> map correctly),
         * so this clFinish is belt-and-braces, not a proven fix; the
         * wait is per call, not per kernel, and costs nothing measurable
         * on the cpu profile. */
        if (ocl->arch == OCL_ARCH_CPU)
            ocl_check(clFinish(ocl->queue), "clFinish");
        p = clEnqueueMapBuffer(ocl->queue, dst, CL_TRUE, CL_MAP_WRITE, off, n,
                               0, NULL, NULL, &err);
        ocl_check(err, "clEnqueueMapBuffer");
        memcpy(p, src, n);
        ocl_check(clEnqueueUnmapMemObject(ocl->queue, dst, p, 0, NULL, NULL),
                  "clEnqueueUnmapMemObject");
        return;
    }
    if (ocl->arch == OCL_ARCH_EGPU && n >= STAGING_MIN) {
        p = staging(ocl, n);
        memcpy(p, src, n);
        src = p;
    }
    ocl_check(clEnqueueWriteBuffer(ocl->queue, dst, CL_TRUE, off, n, src, 0,
                                   NULL, NULL),
              "clEnqueueWriteBuffer");
}

void ocl_read(struct ocl_backend *ocl, cl_mem src, size_t off, void *dst,
              size_t n)
{
    cl_int err;
    void *p;

    if (ocl->arch == OCL_ARCH_CPU || ocl->arch == OCL_ARCH_IGPU) {
        /* See ocl_write: a defensive drain before the map. A blocking map
         * is ordered by the spec, and this clFinish is *not* the fix for
         * the intermittent top-k corruption — that was an overwrite of the
         * topk output slots, handled in clipcl_geoclip_predict (validate +
         * host fallback). Kept as cheap belt-and-braces. */
        if (ocl->arch == OCL_ARCH_CPU)
            ocl_check(clFinish(ocl->queue), "clFinish");
        p = clEnqueueMapBuffer(ocl->queue, src, CL_TRUE, CL_MAP_READ, off, n, 0,
                               NULL, NULL, &err);
        ocl_check(err, "clEnqueueMapBuffer");
        memcpy(dst, p, n);
        ocl_check(clEnqueueUnmapMemObject(ocl->queue, src, p, 0, NULL, NULL),
                  "clEnqueueUnmapMemObject");
        return;
    }
    if (ocl->arch == OCL_ARCH_EGPU && n >= STAGING_MIN) {
        p = staging(ocl, n);
        ocl_check(clEnqueueReadBuffer(ocl->queue, src, CL_TRUE, off, n, p, 0,
                                      NULL, NULL),
                  "clEnqueueReadBuffer");
        memcpy(dst, p, n);
        return;
    }
    ocl_check(clEnqueueReadBuffer(ocl->queue, src, CL_TRUE, off, n, dst, 0,
                                  NULL, NULL),
              "clEnqueueReadBuffer");
}

cl_mem ocl_upload_weight(struct ocl_backend *ocl, const float *src,
                         size_t count, const char *what)
{
    uint16_t *h;
    cl_mem m;
    size_t i;

    if (!ocl->fp16w)
        return ocl_upload(ocl, src, count * sizeof(float), what);
    h = G_malloc(count * sizeof(uint16_t));
    for (i = 0; i < count; i++)
        h[i] = pth_f32_to_f16(src[i]);
    m = ocl_upload(ocl, h, count * sizeof(uint16_t), what);
    G_free(h);
    if (ocl->n_half_bufs == ocl->cap_half_bufs) {
        ocl->cap_half_bufs = ocl->cap_half_bufs ? 2 * ocl->cap_half_bufs : 256;
        ocl->half_bufs =
            G_realloc(ocl->half_bufs, ocl->cap_half_bufs * sizeof(cl_mem));
    }
    ocl->half_bufs[ocl->n_half_bufs++] = m;
    return m;
}

int ocl_is_half(struct ocl_backend *ocl, cl_mem m)
{
    int i;

    for (i = 0; m && i < ocl->n_half_bufs; i++)
        if (ocl->half_bufs[i] == m)
            return 1;
    return 0;
}

void ocl_allow_half(struct ocl_backend *ocl, cl_kernel k)
{
    if (ocl->n_half_kernels < 16)
        ocl->half_kernels[ocl->n_half_kernels++] = k;
}

void ocl_setarg(struct ocl_backend *ocl, cl_kernel k, cl_uint i, size_t size,
                const void *v, const char *what)
{
    if (ocl->n_half_bufs && size == sizeof(cl_mem) &&
        ocl_is_half(ocl, *(cl_mem *)v)) {
        int j;

        for (j = 0; j < ocl->n_half_kernels && ocl->half_kernels[j] != k; j++)
            ;
        if (j == ocl->n_half_kernels)
            G_fatal_error(
                _("OpenCL: internal error: half-precision weights passed "
                  "to a float kernel (%s, argument %u); use precision=fp32"),
                what, i);
    }
    ocl_check(clSetKernelArg(k, i, size, v), what);
}

cl_kernel ocl_kernel(struct ocl_backend *ocl, const char *name)
{
    cl_int err;
    cl_kernel k = clCreateKernel(ocl->program, name, &err);

    if (err != CL_SUCCESS)
        G_fatal_error(_("OpenCL: kernel <%s> not found: %s"), name,
                      ocl_errstr(err));
    return k;
}

cl_kernel ocl_kernel_h(struct ocl_backend *ocl, const char *name)
{
    cl_int err;
    cl_kernel k;

    if (!ocl->program_h)
        G_fatal_error(_("OpenCL: half-precision program not built"));
    k = clCreateKernel(ocl->program_h, name, &err);
    if (err != CL_SUCCESS)
        G_fatal_error(_("OpenCL: kernel <%s> not found: %s"), name,
                      ocl_errstr(err));
    ocl_allow_half(ocl, k);
    return k;
}

void ocl_release(struct ocl_backend *ocl, cl_mem *m)
{
    int i;

    if (*m) {
        for (i = 0; i < ocl->n_half_bufs; i++)
            if (ocl->half_bufs[i] == *m) {
                ocl->half_bufs[i] = ocl->half_bufs[--ocl->n_half_bufs];
                break;
            }
        /* From the end: short-lived buffers are the last ones. */
        for (i = ocl->n_live - 1; i >= 0; i--)
            if (ocl->live[i].m == *m) {
                ocl->live[i] = ocl->live[--ocl->n_live];
                break;
            }
        clReleaseMemObject(*m);
        *m = NULL;
    }
}

void ocl_keep(struct ocl_backend *ocl, cl_mem m)
{
    int i;

    for (i = ocl->n_live - 1; i >= 0; i--)
        if (ocl->live[i].m == m) {
            ocl->live[i].call = 0; /* Calls are numbered from 1. */
            break;
        }
}

void ocl_release_call(struct ocl_backend *ocl)
{
    int i;

    for (i = ocl->n_live - 1; i >= 0; i--)
        if (ocl->live[i].call == ocl->call) {
            cl_mem m = ocl->live[i].m;

            /* The entry moved into slot i was already examined. */
            ocl_release(ocl, &m);
        }
}