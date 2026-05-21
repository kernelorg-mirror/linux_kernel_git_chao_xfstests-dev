// SPDX-License-Identifier: GPL-2.0
// Copyright (c) 2026 Chao Yu <chao@kernel.org>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <sched.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <stdint.h>
#include <stdatomic.h>

// --- hand-rolled from include/uapi/linux/f2fs.h (6.12) ---
#define F2FS_IOCTL_MAGIC                0xf5
#define F2FS_IOC_START_ATOMIC_WRITE     _IO(F2FS_IOCTL_MAGIC, 1)
#define F2FS_IOC_ABORT_ATOMIC_WRITE     _IO(F2FS_IOCTL_MAGIC, 5)
#define F2FS_IOC_GARBAGE_COLLECT        _IOW(F2FS_IOCTL_MAGIC, 6, uint32_t)
#define F2FS_IOC_GARBAGE_COLLECT_RANGE  _IOW(F2FS_IOCTL_MAGIC, 11, struct f2fs_gc_range)
#define F2FS_IOC_WRITE_CHECKPOINT       _IO(F2FS_IOCTL_MAGIC, 7)

struct f2fs_gc_range {
    uint32_t sync;
    uint64_t start;
    uint64_t len;
};

// --- tuneables ---
#define NUM_FILES       1
#define BLOCKS_PER_FILE 128
#define GC_CPU          0
#define EVICT_CPU       1

static char buf[4096] __attribute__((aligned(4096)));

struct af {
    int fd;
    char path[256];
};
static struct af files[NUM_FILES];

static int gc_fd = -1;
static atomic_ulong gc_cycles, gc_real, evict_cycles;
static const char *mnt_dir;
static const char *sysfs_dir;
static int num_gens = 500;

static pthread_barrier_t gen_start, gen_end;
static volatile int gen_go;       // 1 = race, 0 = stop, -1 = exit

static void die(const char *m) { perror(m); _exit(1); }

static void pin_cpu(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) < 0)
        perror("sched_setaffinity");
}

static int setup_file(int i)
{
    struct af *f = &files[i];
    snprintf(f->path, sizeof(f->path), "%s/atomic-%d", mnt_dir, i);

    f->fd = open(f->path, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (f->fd < 0) { perror("open atomic"); return -1; }

    if (write(f->fd, buf, 4096) != 4096) { perror("write pre-atomic"); return -1; }
    if (fsync(f->fd) < 0) { perror("fsync pre-atomic"); return -1; }

    if (ioctl(f->fd, F2FS_IOC_START_ATOMIC_WRITE) < 0) {
        perror("F2FS_IOC_START_ATOMIC_WRITE");
        return -1;
    }

    for (int b = 0; b < BLOCKS_PER_FILE; b++) {
        if (pwrite(f->fd, buf, 4096, 4096 + (off_t)b * 4096) != 4096) {
            perror("pwrite atomic");
            return -1;
        }
    }

    if (sync_file_range(f->fd, 4096, (off_t)BLOCKS_PER_FILE * 4096,
                        SYNC_FILE_RANGE_WRITE | SYNC_FILE_RANGE_WAIT_AFTER) < 0) {
        perror("sync_file_range");
    }

    unlink(f->path);
    return 0;
}

static void teardown_file(int i)
{
    if (files[i].fd >= 0) {
        close(files[i].fd);
        files[i].fd = -1;
    }
}

static uint64_t main_blkaddr = 4096;   // default for 128MB FS
static uint64_t main_segs    = 56;     // (32768-4096)/512

static void *gc_thread(void *_)
{
    pin_cpu(GC_CPU);
    for (;;) {
        pthread_barrier_wait(&gen_start);
        if (gen_go < 0) return NULL;
        while (gen_go) {
            for (uint64_t s = 0; s < main_segs && gen_go; s++) {
                struct f2fs_gc_range range = {
                    .sync  = 1,
                    .start = main_blkaddr + s * 512,
                    .len   = 511,
                };
                int r = ioctl(gc_fd, F2FS_IOC_GARBAGE_COLLECT_RANGE, &range);
                atomic_fetch_add(&gc_cycles, 1);
                if (r == 0)
                    atomic_fetch_add(&gc_real, 1);
            }
        }
        pthread_barrier_wait(&gen_end);
    }
}

static unsigned int evict_seed = 0x1234;
static void *evict_thread(void *_)
{
    pin_cpu(EVICT_CPU);
    for (;;) {
        pthread_barrier_wait(&gen_start);
        if (gen_go < 0) return NULL;
        evict_seed = evict_seed * 1103515245 + 12345;
        unsigned delay = 50 + (evict_seed >> 16) % 8950;
        usleep(delay);
        if (gen_go) {
            teardown_file(0);
            atomic_fetch_add(&evict_cycles, 1);
        }
        pthread_barrier_wait(&gen_end);
    }
}

static char thrash_buf[2 * 1024 * 1024];
static void *spin_thread(void *_)
{
    pin_cpu(GC_CPU);
    volatile char *p = thrash_buf;
    for (;;) {
        pthread_barrier_wait(&gen_start);
        if (gen_go < 0) return NULL;
        size_t i = 0;
        while (gen_go) {
            for (int k = 0; k < 32768 && gen_go; k++) {
                (void)p[i];
                i = (i + 64) & (sizeof(thrash_buf) - 1);
            }
            sched_yield();
        }
        pthread_barrier_wait(&gen_end);
    }
}

#define PAD_BLOCKS_PER_FILE  2       // 8KB = 2 blocks
#define PAD_FILES            512     // ~4MB → ~2 segments past the COW one

static void roll_segments_and_dirty(int verbose)
{
    char path[256];
    static char junk[PAD_BLOCKS_PER_FILE * 4096];
    memset(junk, 'J', sizeof(junk));

    for (int i = 0; i < PAD_FILES; i++) {
        snprintf(path, sizeof(path), "%s/pad-%d", mnt_dir, i);
        int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            if (verbose) perror("open pad");
            continue;
        }
        if (write(fd, junk, sizeof(junk)) != sizeof(junk)) {
            if (verbose) perror("write pad");
        }
        fsync(fd);
        close(fd);
    }
    sync();
    ioctl(gc_fd, F2FS_IOC_WRITE_CHECKPOINT);

    for (int i = 0; i < PAD_FILES; i++) {
        snprintf(path, sizeof(path), "%s/pad-%d", mnt_dir, i);
        unlink(path);
    }
    sync();
    ioctl(gc_fd, F2FS_IOC_WRITE_CHECKPOINT);
}

static int read_int(const char *p)
{
    int v = -1;
    FILE *f = fopen(p, "r");
    if (f) { if (fscanf(f, "%d", &v) != 1) v = -1; fclose(f); }
    return v;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <mnt_dir> <sysfs_dir> [num_gens]\n", argv[0]);
        return 1;
    }
    mnt_dir = argv[1];
    sysfs_dir = argv[2];
    if (argc >= 4) {
        num_gens = atoi(argv[3]);
    }

    setvbuf(stdout, NULL, _IONBF, 0);
    memset(buf, 'A', sizeof(buf));

    char path[512];
    snprintf(path, sizeof(path), "%s/.gc-handle", mnt_dir);
    gc_fd = open(path, O_RDWR | O_CREAT, 0644);
    if (gc_fd < 0) die("open gc handle");

    // Probe: confirm START_ATOMIC works here
    {
        snprintf(path, sizeof(path), "%s/.probe", mnt_dir);
        int t = open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (t < 0) die("probe open");
        if (ioctl(t, F2FS_IOC_START_ATOMIC_WRITE) < 0)
            die("F2FS_IOC_START_ATOMIC_WRITE probe");
        ioctl(t, F2FS_IOC_ABORT_ATOMIC_WRITE);
        close(t);
        unlink(path);
    }
    {
        uint32_t sync_gc = 1;
        int r = ioctl(gc_fd, F2FS_IOC_GARBAGE_COLLECT, &sync_gc);
        if (r < 0 && errno != ENODATA)
            die("F2FS_IOC_GARBAGE_COLLECT probe");
        printf("[*] gc probe: %s\n", r < 0 ? strerror(errno) : "ok");
    }

    // Read main_blkaddr and calculate segments for 128MB FS
    {
        snprintf(path, sizeof(path), "%s/main_blkaddr", sysfs_dir);
        int v = read_int(path);
        if (v > 0) main_blkaddr = v;
        // 128MB / 4KB = 32768 total blocks; 1 seg = 512 blocks.
        main_segs = (32768 - main_blkaddr) / 512;
        printf("[*] sysfs=%s main_blkaddr=%lu main_segs=%lu\n",
               sysfs_dir, (unsigned long)main_blkaddr,
               (unsigned long)main_segs);
    }

    pthread_barrier_init(&gen_start, NULL, 4);
    pthread_barrier_init(&gen_end,   NULL, 4);
    gen_go = 0;

    pthread_t tgc, tev, tsp;
    pthread_create(&tgc, NULL, gc_thread,    NULL);
    pthread_create(&tev, NULL, evict_thread, NULL);
    pthread_create(&tsp, NULL, spin_thread,  NULL);

    printf("[*] generational race: setup → roll → barrier → gc∥evict∥thrash\n");
    printf("[*] gc+thrash on CPU %d, evict on CPU %d\n", GC_CPU, EVICT_CPU);

    char dirty_path[512], moved_path[512];
    snprintf(dirty_path, sizeof(dirty_path), "%s/dirty_segments", sysfs_dir);
    snprintf(moved_path, sizeof(moved_path), "%s/moved_blocks_foreground", sysfs_dir);

    for (int gen = 0; gen < num_gens; gen++) {
        int ok = 0;
        for (int i = 0; i < NUM_FILES; i++) {
            if (setup_file(i) == 0) ok++;
        }
        sync();
        ioctl(gc_fd, F2FS_IOC_WRITE_CHECKPOINT);

        roll_segments_and_dirty(gen == 0);

        int dirty = read_int(dirty_path);
        long moved_before = read_int(moved_path);

        gen_go = 1;
        pthread_barrier_wait(&gen_start);
        usleep(10000);
        gen_go = 0;
        pthread_barrier_wait(&gen_end);

        long moved_after = read_int(moved_path);

        for (int i = 0; i < NUM_FILES; i++)
            teardown_file(i);

        if (gen % 100 == 0) {
            printf("[*] gen=%4d  ok=%d  dirty=%d  moved=%ld  "
                   "gc_real=%lu  gc_tot=%lu  evict=%lu\n",
                   gen, ok, dirty, moved_after - moved_before,
                   atomic_load(&gc_real),
                   atomic_load(&gc_cycles),
                   atomic_load(&evict_cycles));
        }
    }

    gen_go = -1;
    pthread_barrier_wait(&gen_start);
    pthread_join(tgc, NULL);
    pthread_join(tev, NULL);
    pthread_join(tsp, NULL);

    printf("[*] no crash after %d generations\n", num_gens);
    return 0;
}
