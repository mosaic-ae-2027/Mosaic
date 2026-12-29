#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
typedef void (*parallel_fn)(void (*)(void *), void *, unsigned, unsigned);
static parallel_fn next_parallel;
static int output_fd=-1;
struct region { void (*body)(void *); void *data; const char *symbol; long caller_tid; int parent_max; unsigned requested; };
__attribute__((constructor)) static void setup(void) {
 next_parallel=(parallel_fn)dlsym(RTLD_NEXT,"GOMP_parallel");
 const char *path=getenv("FAISS_OMP_PROBE_LOG");
 if(path) output_fd=open(path,O_WRONLY|O_CREAT|O_APPEND,0600);
}
static void wrapped_body(void *opaque) {
 struct region *r=(struct region *)opaque;
 if(output_fd>=0 && omp_get_thread_num()==0 && strstr(r->symbol,"IndexIVF")) {
  char buffer[1024];
  int n=snprintf(buffer,sizeof(buffer),"{\"pid\":%ld,\"caller_tid\":%ld,\"parent_max\":%d,\"requested\":%u,\"actual_team\":%d,\"symbol\":\"%s\"}\n",(long)getpid(),r->caller_tid,r->parent_max,r->requested,omp_get_num_threads(),r->symbol);
  if(n>0 && n<(int)sizeof(buffer)) (void)write(output_fd,buffer,(size_t)n);
 }
 r->body(r->data);
}
void GOMP_parallel(void (*body)(void *),void *data,unsigned threads,unsigned flags) {
 if(!next_parallel) { next_parallel=(parallel_fn)dlsym(RTLD_NEXT,"GOMP_parallel"); if(!next_parallel) _exit(99); }
 Dl_info info;const char *symbol="unknown";
 if(dladdr(__builtin_return_address(0),&info) && info.dli_sname) symbol=info.dli_sname;
 struct region r={body,data,symbol,(long)syscall(SYS_gettid),omp_get_max_threads(),threads};
 next_parallel(wrapped_body,&r,threads,flags);
}
