#ifndef FREQMIND_DEVICE_CONTEXT_H
#define FREQMIND_DEVICE_CONTEXT_H

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

typedef struct {
    int battery_pct, battery_temp_decic, charging;
    int mem_pressure, io_pressure, cpu_pressure;
    long long cpu_stall_us;
} DeviceContext;

static FILE *dc_open(const char *root, const char *node) {
    char path[1024];
    int n = snprintf(path, sizeof path, "%s%s", root, node);
    return n > 0 && (size_t)n < sizeof path ? fopen(path, "r") : NULL;
}

static int dc_line(FILE *fp, char *buf, int size) {
    if (!fgets(buf, size, fp)) return 0;
    if (!strchr(buf, '\n') && !feof(fp)) return 0;
    size_t n = strlen(buf);
    if (n && buf[n - 1] == '\n') buf[--n] = '\0';
    if (n && buf[n - 1] == '\r') buf[n - 1] = '\0';
    return 1;
}

static int dc_scalar(const char *root, const char *node, char *buf, int size) {
    FILE *fp = dc_open(root, node);
    if (!fp) return 0;
    int ok = dc_line(fp, buf, size) && fgetc(fp) == EOF && !ferror(fp);
    fclose(fp);
    return ok;
}

static int dc_integer(const char *root, const char *node, int low, int high) {
    char buf[64], *end;
    if (!dc_scalar(root, node, buf, sizeof buf)) return -1;
    const char *digits = buf + (low < 0 && *buf == '-');
    if (!*digits || digits[strspn(digits, "0123456789")]) return -1;
    errno = 0;
    long v = strtol(buf, &end, 10);
    return !errno && end != buf && !*end && v >= low && v <= high ? (int)v : -1;
}

static int dc_psi(const char *root, const char *node, long long *total) {
    if (total) *total = -1;
    FILE *fp = dc_open(root, node);
    if (!fp) return -1;
    char line[256];
    int result = -1;
    while (dc_line(fp, line, sizeof line)) {
        if (strncmp(line, "some ", 5)) continue;
        if (total) {
            const char *field = strstr(line, " total=");
            if (field) {
                field += 7;
                char *end;
                errno = 0;
                long long ticks = strtoll(field, &end, 10);
                if (!errno && *field >= '0' && *field <= '9' &&
                    (!*end || *end == ' ' || *end == '\t')) *total = ticks;
            }
        }
        const char *p = strstr(line, " avg10=");
        if (!p) break;
        p += 7;
        size_t n = strspn(p, "0123456789");
        if (!n || n > 3) break;
        int value = (int)strtol(p, NULL, 10);
        p += n;
        if (*p == '.') {
            n = strspn(++p, "0123456789");
            if (!n || (value == 100 && strspn(p, "0") != n)) break;
            p += n;
        }
        if (value <= 100 && (!*p || *p == ' ' || *p == '\t')) result = value;
        break;
    }
    fclose(fp);
    return result;
}

static long long dc_boot_ms(const char *root) {
#ifdef CLOCK_BOOTTIME
    struct timespec stamp;
    if (!*root && clock_gettime(CLOCK_BOOTTIME, &stamp) == 0)
        return (long long)stamp.tv_sec * 1000 + stamp.tv_nsec / 1000000;
#endif
    char line[96], *end;
    if (!dc_scalar(root, "/proc/uptime", line, sizeof line)) return -1;
    double seconds = strtod(line, &end);
    if (end == line || (*end && *end != ' ') || !(seconds > 0 && seconds < 1e10)) return -1;
    return (long long)(seconds * 1000 + .5);
}

static int dc_stall_percent(long long previous_ms, long long previous_us,
                            long long now_ms, long long total_us) {
    if (previous_ms <= 0 || now_ms <= previous_ms || previous_us < 0 || total_us < previous_us)
        return -1;
    long long elapsed = now_ms - previous_ms;
    long long stalled = total_us - previous_us;
    if (elapsed < 500 || elapsed > 63000 || stalled > elapsed * 1000 + 10000) return -1;
    return stalled >= elapsed * 1000 ? 100 : (int)(stalled / (elapsed * 10));
}

static long dc_kb(const char *p) {
    char *end;
    errno = 0;
    long v = strtol(p, &end, 10);
    if (errno || end == p || v < 0) return -1;
    if (*end != ' ' && *end != '\t') return -1;
    end += strspn(end, " \t");
    return strcmp(end, "kB") ? -1 : v;
}

static int dc_mem_fallback(const char *root) {
    FILE *fp = dc_open(root, "/proc/meminfo");
    if (!fp) return -1;
    char line[256];
    long total = -1, available = -1;
    while (dc_line(fp, line, sizeof line)) {
        if (!strncmp(line, "MemTotal:", 9)) total = dc_kb(line + 9);
        if (!strncmp(line, "MemAvailable:", 13)) available = dc_kb(line + 13);
        if (total >= 0 && available >= 0) break;
    }
    fclose(fp);
    if (total <= 0 || available < 0 || available > total) return -1;
    double pressure = 100.0 - 500.0 * available / total;
    return pressure > 0 ? (int)pressure : 0;
}

/* Deci-degrees. Keep readings above the highest configurable wall observable. */
static int dc_battery_read(const char *root, const char **source) {
    const char *cache = "/dev/aatempspoof/real_batt_temp";
    char path[1024];
    int length = snprintf(path, sizeof path, "%s%s", root, cache);
    struct stat info;
    if (length > 0 && (size_t)length < sizeof path && stat(path, &info) == 0 &&
        S_ISREG(info.st_mode) && info.st_size > 0 && info.st_size <= 8) {
        double age = difftime(time(NULL), info.st_mtime);
        if (age >= 0 && age <= 180) {
            int temp = dc_integer(root, cache, -400, 2000);
            if (temp != -1) {
                if (source) *source = "aatempspoof";
                return temp;
            }
        }
    }
    int temp = dc_integer(root, "/sys/class/power_supply/battery/temp", -400, 2000);
    if (source) *source = temp == -1 ? "unavailable" : "system";
    return temp;
}

static int dc_battery_temp(const char *root) {
    return dc_battery_read(root, NULL);
}

static DeviceContext device_context_read(const char *root) {
    DeviceContext ctx;
    ctx.battery_pct = dc_integer(root, "/sys/class/power_supply/battery/capacity", 0, 100);
    ctx.battery_temp_decic = dc_battery_temp(root);
    ctx.charging = -1;
    char status[64];
    if (dc_scalar(root, "/sys/class/power_supply/battery/status", status, sizeof status)) {
        if (!strcmp(status, "Charging")) ctx.charging = 1;
        else if (!strcmp(status, "Discharging") || !strcmp(status, "Not charging") ||
                 !strcmp(status, "Full")) ctx.charging = 0;
    }
    ctx.mem_pressure = dc_psi(root, "/proc/pressure/memory", NULL);
    if (ctx.mem_pressure < 0) ctx.mem_pressure = dc_mem_fallback(root);
    ctx.io_pressure = dc_psi(root, "/proc/pressure/io", NULL);
    ctx.cpu_pressure = dc_psi(root, "/proc/pressure/cpu", &ctx.cpu_stall_us);
    return ctx;
}

#endif
