// Keep Darwin's SDK-specific kinfo_proc layout out of Rust.
#include <sys/sysctl.h>
#include <libproc.h>
#include <stdlib.h>

struct entry { int pid; unsigned uid; };

int snapshot(struct entry *out, size_t cap) {
    int mib[] = {CTL_KERN, KERN_PROC, KERN_PROC_ALL, 0};
    struct kinfo_proc *p = calloc(cap, sizeof(*p));
    if (!p) return -1;
    size_t n = cap * sizeof(*p);
    int count = -1;
    if (!sysctl(mib, 4, p, &n, NULL, 0) && n < cap * sizeof(*p) && !(n % sizeof(*p))) {
        count = n / sizeof(*p);
        for (int i = 0; i < count; i++)
            out[i] = (struct entry){p[i].kp_proc.p_pid, p[i].kp_eproc.e_ucred.cr_uid};
    }
    free(p);
    return count;
}

long long rss_kib(int pid) {
    struct proc_taskinfo t;
    if (proc_pidinfo(pid, PROC_PIDTASKINFO, 0, &t, sizeof(t)) != sizeof(t)) return -1;
    return t.pti_resident_size / 1024;
}

size_t args(int pid, char *buf, size_t n) {
    int mib[] = {CTL_KERN, KERN_PROCARGS2, pid};
    return sysctl(mib, 3, buf, &n, NULL, 0) ? 0 : n;
}
