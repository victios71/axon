/* Axon OpenCL backend — real kernels (GPU or PoCL CPU) */
#include "axon_accel.h"
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static cl_context ctx;
static cl_command_queue q;
static cl_device_id dev;
static cl_program prog;
static int ready;

static const char *SRC =
"__kernel void k_matmul(__global const float* A, __global const float* B, __global float* C,\n"
"  const int M, const int K, const int N) {\n"
"  int i = get_global_id(0); int j = get_global_id(1);\n"
"  if (i>=M || j>=N) return;\n"
"  float s=0.f; for (int t=0;t<K;t++) s += A[i*K+t]*B[t*N+j];\n"
"  C[i*N+j]=s;\n"
"}\n"
"__kernel void k_relu(__global const float* X, __global float* O, const int n) {\n"
"  int i=get_global_id(0); if(i<n) O[i]=X[i]>0.f?X[i]:0.f;\n"
"}\n"
"__kernel void k_vecadd(__global const float* X, __global const float* Y, __global float* O, const int n) {\n"
"  int i=get_global_id(0); if(i<n) O[i]=X[i]+Y[i];\n"
"}\n"
"__kernel void k_vecmul(__global const float* X, __global const float* Y, __global float* O, const int n) {\n"
"  int i=get_global_id(0); if(i<n) O[i]=X[i]*Y[i];\n"
"}\n"
"__kernel void k_scale(__global float* X, const float s, const int n) {\n"
"  int i=get_global_id(0); if(i<n) X[i]*=s;\n"
"}\n"
"__kernel void k_sgd(__global float* W, __global const float* G, const float lr, const int n) {\n"
"  int i=get_global_id(0); if(i<n) W[i]-=lr*G[i];\n"
"}\n"
"__kernel void k_fill(__global float* X, const float v, const int n) {\n"
"  int i=get_global_id(0); if(i<n) X[i]=v;\n"
"}\n";

static cl_kernel k_matmul, k_relu, k_vecadd, k_vecmul, k_scale, k_sgd, k_fill;

int axon_accel_init(void) {
  if (ready) return 1;
  cl_int err;
  cl_platform_id plat;
  cl_uint np = 0;
  err = clGetPlatformIDs(1, &plat, &np);
  if (err || !np) return 0;
  err = clGetDeviceIDs(plat, CL_DEVICE_TYPE_ALL, 1, &dev, NULL);
  if (err) return 0;
  ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
  if (err) return 0;
  q = clCreateCommandQueueWithProperties(ctx, dev, NULL, &err);
  if (err) {
    /* fallback deprecated API */
    q = clCreateCommandQueue(ctx, dev, 0, &err);
  }
  if (err) return 0;
  size_t len = strlen(SRC);
  prog = clCreateProgramWithSource(ctx, 1, &SRC, &len, &err);
  if (err) return 0;
  err = clBuildProgram(prog, 1, &dev, "-cl-fast-relaxed-math", NULL, NULL);
  if (err) {
    char log[4096];
    clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof(log), log, NULL);
    fprintf(stderr, "axon OpenCL build: %s\n", log);
    return 0;
  }
  k_matmul = clCreateKernel(prog, "k_matmul", &err);
  k_relu   = clCreateKernel(prog, "k_relu", &err);
  k_vecadd = clCreateKernel(prog, "k_vecadd", &err);
  k_vecmul = clCreateKernel(prog, "k_vecmul", &err);
  k_scale  = clCreateKernel(prog, "k_scale", &err);
  k_sgd    = clCreateKernel(prog, "k_sgd", &err);
  k_fill   = clCreateKernel(prog, "k_fill", &err);
  ready = 1;
  return 1;
}

void axon_accel_shutdown(void) {
  if (!ready) return;
  clReleaseKernel(k_matmul); clReleaseKernel(k_relu);
  clReleaseKernel(k_vecadd); clReleaseKernel(k_vecmul);
  clReleaseKernel(k_scale); clReleaseKernel(k_sgd); clReleaseKernel(k_fill);
  clReleaseProgram(prog); clReleaseCommandQueue(q); clReleaseContext(ctx);
  ready = 0;
}

const char *axon_accel_vendor(void) {
  static char name[256] = "opencl";
  if (ready && dev) {
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name), name, NULL);
  }
  return name;
}

/* Host-side buffers tracked as handles = pointer cast */
int64_t axon_buf_alloc(size_t bytes) {
  void *p = calloc(1, bytes ? bytes : 1);
  return (int64_t)(uintptr_t)p;
}
void axon_buf_free(int64_t h) { if (h) free((void*)(uintptr_t)h); }
void axon_buf_write(int64_t h, const void *src, size_t n) {
  if (h && src && n) memcpy((void*)(uintptr_t)h, src, n);
}
void axon_buf_read(int64_t h, void *dst, size_t n) {
  if (h && dst && n) memcpy(dst, (void*)(uintptr_t)h, n);
}

static cl_mem upload(const float *p, size_t n, cl_int *err) {
  return clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, n * sizeof(float), (void*)p, err);
}
static cl_mem upload_rw(float *p, size_t n, cl_int *err) {
  return clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, n * sizeof(float), p, err);
}

int axon_matmul(int64_t A, int64_t B, int64_t C, int m, int k, int n) {
  if (!ready && !axon_accel_init()) return -1;
  float *a = (float*)(uintptr_t)A, *b = (float*)(uintptr_t)B, *c = (float*)(uintptr_t)C;
  if (!a||!b||!c) return -1;
  cl_int err;
  cl_mem dA = upload(a, (size_t)m*k, &err);
  cl_mem dB = upload(b, (size_t)k*n, &err);
  cl_mem dC = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)m*n*sizeof(float), NULL, &err);
  clSetKernelArg(k_matmul, 0, sizeof(cl_mem), &dA);
  clSetKernelArg(k_matmul, 1, sizeof(cl_mem), &dB);
  clSetKernelArg(k_matmul, 2, sizeof(cl_mem), &dC);
  clSetKernelArg(k_matmul, 3, sizeof(int), &m);
  clSetKernelArg(k_matmul, 4, sizeof(int), &k);
  clSetKernelArg(k_matmul, 5, sizeof(int), &n);
  size_t g[2] = {(size_t)m, (size_t)n};
  err = clEnqueueNDRangeKernel(q, k_matmul, 2, NULL, g, NULL, 0, NULL, NULL);
  clEnqueueReadBuffer(q, dC, CL_TRUE, 0, (size_t)m*n*sizeof(float), c, 0, NULL, NULL);
  clReleaseMemObject(dA); clReleaseMemObject(dB); clReleaseMemObject(dC);
  return err == CL_SUCCESS ? 0 : -1;
}

int axon_relu(int64_t X, int64_t O, int n) {
  if (!ready && !axon_accel_init()) return -1;
  float *x = (float*)(uintptr_t)X, *o = (float*)(uintptr_t)O;
  cl_int err;
  cl_mem dX = upload(x, (size_t)n, &err);
  cl_mem dO = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, (size_t)n*sizeof(float), NULL, &err);
  clSetKernelArg(k_relu, 0, sizeof(cl_mem), &dX);
  clSetKernelArg(k_relu, 1, sizeof(cl_mem), &dO);
  clSetKernelArg(k_relu, 2, sizeof(int), &n);
  size_t g = (size_t)n;
  err = clEnqueueNDRangeKernel(q, k_relu, 1, NULL, &g, NULL, 0, NULL, NULL);
  clEnqueueReadBuffer(q, dO, CL_TRUE, 0, (size_t)n*sizeof(float), o, 0, NULL, NULL);
  clReleaseMemObject(dX); clReleaseMemObject(dO);
  return err == CL_SUCCESS ? 0 : -1;
}

int axon_vecadd(int64_t X, int64_t Y, int64_t O, int n) {
  if (!ready && !axon_accel_init()) return -1;
  float *x=(float*)(uintptr_t)X,*y=(float*)(uintptr_t)Y,*o=(float*)(uintptr_t)O;
  cl_int err;
  cl_mem dX=upload(x,n,&err), dY=upload(y,n,&err);
  cl_mem dO=clCreateBuffer(ctx,CL_MEM_WRITE_ONLY,(size_t)n*sizeof(float),NULL,&err);
  clSetKernelArg(k_vecadd,0,sizeof(cl_mem),&dX);
  clSetKernelArg(k_vecadd,1,sizeof(cl_mem),&dY);
  clSetKernelArg(k_vecadd,2,sizeof(cl_mem),&dO);
  clSetKernelArg(k_vecadd,3,sizeof(int),&n);
  size_t g=(size_t)n;
  err=clEnqueueNDRangeKernel(q,k_vecadd,1,NULL,&g,NULL,0,NULL,NULL);
  clEnqueueReadBuffer(q,dO,CL_TRUE,0,(size_t)n*sizeof(float),o,0,NULL,NULL);
  clReleaseMemObject(dX);clReleaseMemObject(dY);clReleaseMemObject(dO);
  return err==CL_SUCCESS?0:-1;
}

int axon_sigmoid(int64_t X, int64_t O, int n) {
  /* host fallback for sigmoid */
  float *x=(float*)(uintptr_t)X,*o=(float*)(uintptr_t)O;
  if(!x||!o) return -1;
  for(int i=0;i<n;i++){
    float v=x[i];
    if(v>15) o[i]=1; else if(v<-15) o[i]=0;
    else { float e = v>0 ? 1.f/(1.f+1.f/(1.f+v*0.2f)) : 1.f/(1.f+1.f/(1.f-v*0.2f)); o[i]=v>0?e:1.f-e; }
  }
  return 0;
}

int axon_softmax(int64_t X, int64_t O, int n) {
  float *x=(float*)(uintptr_t)X,*o=(float*)(uintptr_t)O;
  if(!x||!o||n<1) return -1;
  float mx=x[0]; for(int i=1;i<n;i++) if(x[i]>mx) mx=x[i];
  float sum=0; for(int i=0;i<n;i++){ float v=x[i]-mx; if(v<-20) v=-20; o[i]=1.f+v+v*v*0.5f; if(o[i]<0.01f)o[i]=0.01f; sum+=o[i]; }
  for(int i=0;i<n;i++) o[i]/=sum; return 0;
}

int axon_reduce_sum(int64_t X, int64_t O, int n) {
  float *x=(float*)(uintptr_t)X,*o=(float*)(uintptr_t)O;
  float s=0; for(int i=0;i<n;i++) s+=x[i]; o[0]=s; return 0;
}

int axon_sgd_step(int64_t W, int64_t G, int n, float lr) {
  if (!ready && !axon_accel_init()) return -1;
  float *w=(float*)(uintptr_t)W,*g=(float*)(uintptr_t)G;
  cl_int err;
  cl_mem dW=upload_rw(w,n,&err), dG=upload(g,n,&err);
  clSetKernelArg(k_sgd,0,sizeof(cl_mem),&dW);
  clSetKernelArg(k_sgd,1,sizeof(cl_mem),&dG);
  clSetKernelArg(k_sgd,2,sizeof(float),&lr);
  clSetKernelArg(k_sgd,3,sizeof(int),&n);
  size_t gs=(size_t)n;
  err=clEnqueueNDRangeKernel(q,k_sgd,1,NULL,&gs,NULL,0,NULL,NULL);
  clEnqueueReadBuffer(q,dW,CL_TRUE,0,(size_t)n*sizeof(float),w,0,NULL,NULL);
  clReleaseMemObject(dW);clReleaseMemObject(dG);
  return err==CL_SUCCESS?0:-1;
}
