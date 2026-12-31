#ifndef FREQMIND_DEVICE_CONTEXT_H
#define FREQMIND_DEVICE_CONTEXT_H

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int battery_pct, battery_temp_decic, charging;
    int mem_pressure, io_pressure, cpu_pressure;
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

static int dc_psi(const char *root, const char *node) {
    FILE *fp = dc_open(root, node);
    if (!fp) return -1;
    char line[256];
    int result = -1;
    while (dc_line(fp, line, sizeof line)) {
        if (strncmp(line, "some ", 5)) continue;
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
static int dc_battery_temp(const char *root) {
    return dc_integer(root, "/sys/class/power_supply/battery/temp", -400, 2000);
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
    ctx.mem_pressure = dc_psi(root, "/proc/pressure/memory");
    if (ctx.mem_pressure < 0) ctx.mem_pressure = dc_mem_fallback(root);
    ctx.io_pressure = dc_psi(root, "/proc/pressure/io");
    ctx.cpu_pressure = dc_psi(root, "/proc/pressure/cpu");
    return ctx;
}

#endif
