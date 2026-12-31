#undef NDEBUG
#include <assert.h>
#ifdef _WIN32
#include <direct.h>
#define make_dir(path) _mkdir(path)
#else
#include <sys/stat.h>
#define make_dir(path) mkdir(path, 0700)
#endif
#include "../src/device_context.h"

static void fixture(const char *path, const char *text) {
    FILE *fp = fopen(path, "w");
    assert(fp);
    assert(fputs(text, fp) >= 0);
    assert(fclose(fp) == 0);
}

static void unknown(DeviceContext ctx) {
    assert(ctx.battery_pct == -1 && ctx.battery_temp_decic == -1 && ctx.charging == -1);
    assert(ctx.mem_pressure == -1 && ctx.io_pressure == -1 && ctx.cpu_pressure == -1);
}

int main(void) {
    assert(make_dir("fixture") == 0);
    unknown(device_context_read("fixture"));
    assert(make_dir("fixture/sys") == 0);
    assert(make_dir("fixture/sys/class") == 0);
    assert(make_dir("fixture/sys/class/power_supply") == 0);
    assert(make_dir("fixture/sys/class/power_supply/battery") == 0);
    assert(make_dir("fixture/proc") == 0);
    assert(make_dir("fixture/proc/pressure") == 0);
    fixture("fixture/sys/class/power_supply/battery/capacity", "87\n");
    fixture("fixture/sys/class/power_supply/battery/temp", "415\n");
    fixture("fixture/sys/class/power_supply/battery/status", "Charging\n");
    fixture("fixture/proc/pressure/memory", "some avg10=8.99 avg60=4.00\nfull avg10=3.00\n");
    fixture("fixture/proc/pressure/io", "some avg10=100.00 avg60=5.55\n");
    fixture("fixture/proc/pressure/cpu", "some avg10=0.00 avg60=1.00\n");
    fixture("fixture/proc/meminfo", "MemTotal:  1000 kB\nMemAvailable: 100 kB\n");
    DeviceContext ctx = device_context_read("fixture");
    assert(ctx.battery_pct == 87 && ctx.battery_temp_decic == 415 && ctx.charging == 1);
    assert(ctx.cpu_stall_us == -1);
    fixture("fixture/proc/pressure/cpu", "some avg10=4.12 total=4500000000\nfull avg10=0.0 total=100\n");
    DeviceContext pressure = device_context_read("fixture");
    assert(pressure.cpu_stall_us == 4500000000LL && pressure.cpu_pressure == 4);
    fixture("fixture/proc/pressure/cpu", "some avg10=9.50 total=10abc\n");
    pressure = device_context_read("fixture");
    assert(pressure.cpu_stall_us == -1 && pressure.cpu_pressure == 9);
    assert(dc_stall_percent(1000, 50000, 4000, 1550000) == 50);
    assert(dc_stall_percent(1000, 50000, 4000, 50000) == 0);
    assert(dc_stall_percent(1000, 50000, 4000, 3051000) == 100);
    assert(dc_stall_percent(1000, 50000, 4000, 9050000) == -1);
    assert(dc_stall_percent(1000, 50000, 1000, 55000) == -1);
    assert(dc_stall_percent(1000, 50000, 4000, 49999) == -1);
    assert(dc_stall_percent(1000, 50000, 65000, 1050000) == -1);
    assert(dc_stall_percent(1000, 50000, 1100, 105000) == -1);
    fixture("fixture/sys/class/power_supply/battery/temp", "1200\n");
    assert(dc_battery_temp("fixture") == 1200);
    fixture("fixture/sys/class/power_supply/battery/temp", "1210\n");
    assert(dc_battery_temp("fixture") == 1210);
    assert(ctx.mem_pressure == 8 && ctx.io_pressure == 100 && ctx.cpu_pressure == 0);

    fixture("fixture/proc/pressure/memory", "full avg10=33.4\n");
    fixture("fixture/sys/class/power_supply/battery/status", "Discharging\n");
    ctx = device_context_read("fixture");
    assert(ctx.mem_pressure == 50 && ctx.charging == 0);
    fixture("fixture/proc/meminfo", "MemAvailable: 500 kB\nMemTotal: 1000 kB\n");
    assert(device_context_read("fixture").mem_pressure == 0);
    fixture("fixture/proc/meminfo", "MemAvailable: 0 kB\nMemTotal: 1000 kB\n");
    assert(device_context_read("fixture").mem_pressure == 100);

    fixture("fixture/sys/class/power_supply/battery/capacity", "101\n");
    fixture("fixture/sys/class/power_supply/battery/temp", "415C\n");
    fixture("fixture/sys/class/power_supply/battery/status", "Unknown\n");
    fixture("fixture/proc/meminfo", "MemTotal: 0 kB\nMemAvailable: 100 kB\n");
    fixture("fixture/proc/pressure/memory", "some avg10=100.01\n");
    fixture("fixture/proc/pressure/io", "some avg10=3e1\n");
    fixture("fixture/proc/pressure/cpu", "some avg10=NaN\n");
    unknown(device_context_read("fixture"));
    puts("device context OK");
    return 0;
}
