/* NPB timer-boundary L3 collection on AMD Family 19h (Zen 4).
 * Link with --wrap=timer_{start,stop}[ _ ] (see build_nas_llc.sh).
 * Counts coherent L3 accesses from SMT thread 0 on every CCX; separately
 * records SMT thread 1. Other processes on the selected CPUs still count.
 * This is deliberately not described as a process-private load-miss rate.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int leaders[256], members[256][3], cpus[256], count, active, starts;
static double started;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void fail(const char *what) {
    perror(what);
    _exit(90); /* Never continue with silently missing counters. */
}

static int integer_env(const char *name, int fallback) {
    const char *s = getenv(name);
    return s ? atoi(s) : fallback;
}

static int open_event(int type, int cpu, unsigned mask, unsigned threads, int group) {
    struct perf_event_attr a = {0};
    a.size = sizeof(a);
    a.type = type;
    /* All slices/cores; the originating SMT thread is explicitly filtered. */
    a.config = 4 | ((uint64_t)mask << 8) | (1ULL << 46) |
               (1ULL << 47) | ((uint64_t)threads << 56);
    a.disabled = group < 0;
    a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
                    PERF_FORMAT_TOTAL_TIME_RUNNING;
    int fd = syscall(__NR_perf_event_open, &a, -1, cpu, group, PERF_FLAG_FD_CLOEXEC);
    if (fd < 0) fail("perf_event_open amd_l3");
    return fd;
}

static void begin(void) {
    FILE *f = fopen("/sys/bus/event_source/devices/amd_l3/type", "r");
    int type;
    if (!f || fscanf(f, "%d", &type) != 1) fail("amd_l3/type (modprobe amd_uncore)");
    fclose(f);
    f = fopen("/sys/bus/event_source/devices/amd_l3/cpumask", "r");
    char mask[2048];
    if (!f || !fgets(mask, sizeof(mask), f)) fail("amd_l3/cpumask");
    fclose(f);
    count = 0;
    for (char *tok = strtok(mask, ",\n"); tok; tok = strtok(NULL, ",\n")) {
        int first, last;
        if (sscanf(tok, "%d-%d", &first, &last) != 2) first = last = atoi(tok);
        for (int cpu = first; cpu <= last; ++cpu) {
            if (count >= 256) { errno = E2BIG; fail("CCX count"); }
            cpus[count] = cpu;
            leaders[count] = open_event(type, cpu, 0xff, 1, -1);
            members[count][0] = open_event(type, cpu, 0x01, 1, leaders[count]);
            members[count][1] = open_event(type, cpu, 0xff, 2, leaders[count]);
            members[count][2] = open_event(type, cpu, 0x01, 2, leaders[count]);
            ++count;
        }
    }
    if (!count) { errno = ENODEV; fail("No L3 PMUs"); }
    for (int i = 0; i < count; ++i) {
        if (ioctl(leaders[i], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP) ||
            ioctl(leaders[i], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP)) fail("enable L3 group");
    }
    started = now();
    active = 1;
    const char *path = getenv("NPB_LLC_OUTPUT");
    char marker[4096];
    if (snprintf(marker, sizeof(marker), "%s.started", path) >= (int)sizeof(marker)) {
        errno = ENAMETOOLONG; fail("marker path");
    }
    f = fopen(marker, "w");
    if (!f) fail("ROI marker");
    fprintf(f, "%.9f\n", started);
    fclose(f);
}

static void finish(void) {
    double ended = now();
    for (int i = 0; i < count; ++i)
        if (ioctl(leaders[i], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP)) fail("disable L3 group");
    FILE *f = fopen(getenv("NPB_LLC_OUTPUT"), "w");
    if (!f) fail("L3 result file");
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    fprintf(f, "{\n  \"scope\": \"SMT0-origin coherent L3 requests during NPB timed region; SMT1 counted separately\",\n"
               "  \"event\": \"amd_l3/event=0x04,umask=0xff/ and umask=0x01\",\n"
               "  \"seconds\": %.9f,\n  \"max_rss_kib_at_roi_end\": %ld,\n  \"ccx\": [\n",
               ended - started, usage.ru_maxrss);
    for (int i = 0; i < count; ++i) {
        /* nr, time_enabled, time_running, SMT0 accesses/misses, SMT1 accesses/misses */
        uint64_t v[7];
        if (read(leaders[i], v, sizeof(v)) != sizeof(v) || v[0] != 4) {
            errno = EIO; fail("read L3 group");
        }
        fprintf(f, "    {\"cpu\": %d, \"enabled_ns\": %" PRIu64
                   ", \"running_ns\": %" PRIu64 ", \"accesses\": %" PRIu64
                   ", \"misses\": %" PRIu64 ", \"smt1_accesses\": %" PRIu64
                   ", \"smt1_misses\": %" PRIu64 "}%s\n",
                cpus[i], v[1], v[2], v[3], v[4], v[5], v[6], i + 1 == count ? "" : ",");
        for (int j = 0; j < 3; ++j) close(members[i][j]);
        close(leaders[i]);
    }
    fprintf(f, "  ]\n}\n");
    if (fclose(f)) fail("flush L3 results");
    active = 0;
}

static void on_start(int n) {
    if (!getenv("NPB_LLC_OUTPUT") || n != integer_env("NPB_LLC_TIMER", 1)) return;
    if (++starts <= integer_env("NPB_LLC_SKIP", 0)) return;
    if (active || starts > integer_env("NPB_LLC_SKIP", 0) + 1) {
        errno = EINVAL; fail("Unexpected repeated NPB ROI");
    }
    begin();
}

static void on_stop(int n) {
    if (active && n == integer_env("NPB_LLC_TIMER", 1)) finish();
}

void __real_timer_start_(int *) __attribute__((weak));
void __real_timer_stop_(int *) __attribute__((weak));
void __real_timer_start(int) __attribute__((weak));
void __real_timer_stop(int) __attribute__((weak));
void __wrap_timer_start_(int *n) { on_start(*n); __real_timer_start_(n); }
void __wrap_timer_stop_(int *n) { __real_timer_stop_(n); on_stop(*n); }
void __wrap_timer_start(int n) { on_start(n); __real_timer_start(n); }
void __wrap_timer_stop(int n) { __real_timer_stop(n); on_stop(n); }

#ifdef NPB_LLC_STANDALONE
int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: l3_idle OUTPUT SECONDS\n"); return 2; }
    setenv("NPB_LLC_OUTPUT", argv[1], 1);
    begin();
    double seconds = atof(argv[2]);
    struct timespec delay = {.tv_sec = (time_t)seconds,
                            .tv_nsec = (long)((seconds - (time_t)seconds) * 1e9)};
    while (nanosleep(&delay, &delay) && errno == EINTR) {}
    finish();
    return 0;
}
#endif
