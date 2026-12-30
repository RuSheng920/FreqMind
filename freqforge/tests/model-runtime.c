/* Host-only checks. Compile with -Ifreqforge/src, run with the module directory as argv[1].
 * Optional arguments: number of training updates and destination of a comparison snapshot.
 * Never load or modify a device's online state. */
#define main freqmind_main
#include "freqmindd.c"
#undef main

static int load_step(Net *net, Cfg cfg) {
    State st;
    state_defaults(&st);
    cfg.eps = 0;
    for (int i = 0; i < 28; i++) {
        Obs o = {0};
        float x[FEAT_DIM];
        o.prev_cpu_pct = st.prev_cpu;
        o.prev_gpu_pct = st.prev_gpu;
        float cc = st.prev_cpu / 100.f, gc = st.prev_gpu / 100.f;
        o.cpu_util = clip01((i < 5 ? .06f : .72f) / cc);
        o.gpu_util = clip01((i < 5 ? .05f : .88f) / gc);
        o.cpu_power = est_power_cpu(cc, o.cpu_util);
        o.gpu_power = est_power_gpu(gc, o.gpu_util);
        o.cpu_freq_ratio = cc;
        o.gpu_freq_ratio = gc;
        float t = i < 13 ? 52 : (i < 15 ? 83 : (i < 18 ? 93 : 52));
        o.cpu_temp = o.gpu_temp = t;
        build_features(&st, &o, x); /* paused, no previous sample */
        int a = choose_action(net, &cfg, x), applied, cp, gp;
        shield_apply(&cfg, &st, t, t, a, net, &applied, &cp, &gp);
        printf("step=%d T=%.0f cpu=%d gpu=%d cooldown=%d\n", i, t, cp, gp, st.cooldown);
        if (i == 4 && (cp > 45 || gp > 50)) return 2;
        if (i >= 7 && i < 13 && (cp != 75 || gp != 82)) return 3;
        if (i >= 13 && i < 15 && (cp > cfg.soft_cpu || gp > cfg.soft_gpu)) return 4;
        if (i >= 15 && i < 27 && (cp != 30 || gp != 30)) return 5;
        if (i == 27 && (cp <= 30 || gp <= 30)) return 6;
    }
    return 0;
}

static int bench(Net *net, Net *target, Cfg *cfg, int count, const char *out) {
    State st;
    state_defaults(&st);
    Trans rep[MAX_REPLAY] = {0};
    srand(7);
    for (int i = 0; i < MAX_REPLAY; i++) {
        Obs obs;
        synthetic_obs(&st, &obs, i);
        build_features(&st, &obs, rep[i].x);
        rep[i].a = i % net->n_actions;
        decode_action(net, rep[i].a, &st.prev_cpu, &st.prev_gpu);
        synthetic_obs(&st, &obs, i + 1);
        build_features(&st, &obs, rep[i].x2);
        rep[i].r = (float)(i % 10) * 0.1f;
    }
    clock_t start = clock();
    for (int i = 0; i < count; i++) learn_once(net, target, cfg, rep, MAX_REPLAY);
    double elapsed = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("updates=%d us_per_update=%.3f\n", count, 1e6 * elapsed / count);
    return save_live(out, net, target);
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 4) return 1;
    Paths paths;
    paths_init(&paths, argv[1]);
    Net net, target;
    Cfg cfg;
    cfg_defaults(&cfg);
    if (parse_policy(paths.ai_policy, NULL, &net, &target, &cfg)) return 1;
    int rc = load_step(&net, cfg);
    if (!rc && argc == 4) {
        int count = atoi(argv[2]);
        rc = count > 0 ? bench(&net, &target, &cfg, count, argv[3]) : 1;
    }
    net_free(&net);
    net_free(&target);
    return rc;
}
