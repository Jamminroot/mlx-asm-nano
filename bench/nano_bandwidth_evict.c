// Drop the clean cached pages of files (no root, nothing is modified).
// Prints residency before and after; exit 1 if more than 2 % stays.
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
static double resident(char *p,size_t n){
    size_t k=(n+getpagesize()-1)/getpagesize(),s=0;
    char *v=malloc(k);
    if(!v || mincore(p,n,v)){ perror("mincore");exit(2); }
    for(size_t i=0;i<k;i++) s+=v[i]&1;
    free(v);
    return 100.*s/k;
}
int main(int c,char **v){
    int left=0,look=c>1 && v[1][0]=='-'; // "-": only look
    for(int i=1+look;i<c;i++){
        int fd=open(v[i],O_RDONLY);
        struct stat s;
        if(fd<0 || fstat(fd,&s)){ perror(v[i]);return 2; }
        char *p=mmap(NULL,s.st_size,PROT_READ,MAP_SHARED,fd,0);
        if(p==MAP_FAILED){ perror("mmap");return 2; }
        double was=resident(p,s.st_size);
        if(!look && msync(p,s.st_size,MS_INVALIDATE)) perror("msync");
        double now=resident(p,s.st_size);
        printf("resident %.1f%% -> %.1f%% %s\n",was,now,v[i]);
        left|=now>2;
        munmap(p,s.st_size);close(fd);
    }
    return look?0:left;
}
