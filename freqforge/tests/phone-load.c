/* Host-only closed loop. Fixed weights, no exploration, no device I/O.
 * Score the cap in effect during each interval, before the next decision. */
#define main freqmind_main
#include "freqmindd.c"
#undef main
#undef NDEBUG
#include <assert.h>

typedef struct { int gap, motion, cpu, gpu, steps; } Totals;

static void report(const char *name, int history, Totals t) {
    double n = t.steps;
    printf("%-9s profile=%d gap=%.3f motion=%.3f caps=%.3f/%.3f\n",
           name, history, t.gap/n, t.motion/n, t.cpu/n, t.gpu/n);
}

/* Use a local generator so that both builds see the same demands on all hosts. */
static void jitter(unsigned *seed, int *c, int *g) {
    *seed = *seed * 1664525u + 1013904223u;
    *c += (int)((*seed >> 16) % 15) - 7;
    *g += (int)((*seed >> 8) % 15) - 7;
}

static void run(const Net *net, const Cfg *cfg, const char *name, int dc, int dg,
                int period, int history, Totals *sum, unsigned seed) {
    State st;
    state_defaults(&st);
    DeviceContext ctx = {80, 300, 0, 0, 0, 0};
    Profile profiles[SCENES] = {0};
    int gap = 0, motion = 0, cpu_sum = 0, gpu_sum = 0;
    int mixed = !strcmp(name, "mixed"), varied = !strcmp(name, "varied");
    const int steps = 120;
    for (int i = -8; i < steps; ++i) {
        int high = i >= 0 && (!period || i % period < period / 2);
        int c = high ? dc : 6, g = high ? dg : 5;
        if (i >= 0 && mixed) {
            static const int phases[][2] = {{10,8}, {65,22}, {35,82}, {80,87}, {20,20}};
            int phase = i / 8 % 5;
            c = phases[phase][0];
            g = phases[phase][1];
            jitter(&seed, &c, &g);
        } else if (i >= 0 && varied) {
            if (i % 6 == 0) {
                seed = seed * 1664525u + 1013904223u;
                dc = 8 + (seed >> 16) % 85;
                dg = 8 + (seed >> 8) % 85;
            }
            c = dc;
            g = dg;
            jitter(&seed, &c, &g);
        }
        int pc = st.prev_cpu, pg = st.prev_gpu;
        Obs o = {.cpu_valid=1, .gpu_valid=1, .cpu_temp_valid=1, .gpu_temp_valid=1,
                 .cpu_temp=52, .gpu_temp=52, .prev_cpu_pct=pc, .prev_gpu_pct=pg,
                 .cpu_util=clip01((float)c / pc), .gpu_util=clip01((float)g / pg),
                 .cpu_freq_ratio=pc * .01f, .gpu_freq_ratio=pg * .01f};
        o.cpu_power = est_power_cpu(o.cpu_freq_ratio, o.cpu_util);
        o.gpu_power = est_power_gpu(o.gpu_freq_ratio, o.gpu_util);
        float x[FEAT_DIM];
        build_features(&st, &o, x);
        Profile *p = history ? &profiles[workload(x[2], x[3])] : NULL;
        if (p && st.have_last) profile_update(p, &o, i + 8);
        int a = greedy_action(net, x), out, cpu, gpu;
        adaptive_action(cfg, &st, net, &o, ctx, p, i == -8, a, &out, &cpu, &gpu);
        assert(cpu == st.prev_cpu && gpu == st.prev_gpu && out == encode_action(net, cpu, gpu));
        assert(abs(cpu - pc) <= cfg->max_switch && abs(gpu - pg) <= cfg->max_switch);
        st.p_util_c = o.cpu_util;
        st.p_util_g = o.gpu_util;
        st.last_obs_prev_cpu = pc;
        st.last_obs_prev_gpu = pg;
        st.have_last = history;
        if (i < 0) continue;
        gap += (c > pc ? c - pc : 0) + (g > pg ? g - pg : 0);
        motion += abs(cpu - pc) + abs(gpu - pg);
        cpu_sum += pc;
        gpu_sum += pg;
    }
    if (sum) {
        sum->gap += gap;
        sum->motion += motion;
        sum->cpu += cpu_sum;
        sum->gpu += gpu_sum;
        sum->steps += steps;
    } else report(name, history, (Totals){gap, motion, cpu_sum, gpu_sum, steps});
}

int main(int argc, char **argv) {
    int stress = argc == 3 && !strcmp(argv[2], "--stress");
    if (argc != 2 && !stress && !(argc == 3 && !strcmp(argv[2], "--sweep"))) return 1;
    Paths paths;
    paths_init(&paths, argv[1]);
    Net net, target;
    Cfg cfg;
    cfg_defaults(&cfg);
    if (parse_policy(paths.ai_policy, NULL, &net, &target, &cfg)) return 2;
    for (int h = 0; h <= 1; h++) {
        if (stress) {
            Totals mixed = {0}, varied = {0};
            for (unsigned seed = 1000; seed < 1512; seed++) {
                run(&net, &cfg, "mixed", 0, 0, 0, h, &mixed, seed);
                run(&net, &cfg, "varied", 0, 0, 0, h, &varied, seed);
            }
            report("mixed", h, mixed);
            report("varied", h, varied);
            continue;
        }
        if (argc == 3) {
            Totals sum = {0};
            for (int c = 1; c <= 100; c++)
                for (int g = 1; g <= 100; g++)
                    run(&net, &cfg, "steady", c, g, 0, h, &sum, 17);
            report("steady", h, sum);
            continue;
        }
        run(&net, &cfg, "idle", 6, 5, 0, h, NULL, 17);
        run(&net, &cfg, "medium", 45, 40, 0, h, NULL, 17);
        run(&net, &cfg, "cpu", 92, 10, 0, h, NULL, 17);
        run(&net, &cfg, "gpu", 25, 94, 0, h, NULL, 17);
        run(&net, &cfg, "game", 72, 88, 0, h, NULL, 17);
        run(&net, &cfg, "burst", 82, 90, 12, h, NULL, 17);
        run(&net, &cfg, "mixed", 0, 0, 0, h, NULL, 17);
    }
    net_free(&net);
    net_free(&target);
    return 0;
}
