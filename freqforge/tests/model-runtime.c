/* Host-only checks. Compile with -Ifreqforge/src, run with the module directory as argv[1].
 * Optional arguments: number of training updates and destination of a comparison snapshot.
 * Never load or modify a device's online state. */
#define main freqmind_main
#include "freqmindd.c"
#undef main
#undef NDEBUG
#include <assert.h>

static void test_adaptive(const Net *net, Cfg cfg, const char *snapshot) {
    Profiles db = {0};
    Profile *light = profile_find(&db, app_key("com.example.light"), 1);
    Profile *busy = profile_find(&db, app_key("com.example.busy"), 1);
    assert(light && busy && light != busy);
    assert(!app_key("../invalid") && !app_key("com..invalid"));
    Obs obs = {.cpu_valid=1, .gpu_valid=1, .prev_cpu_pct=75, .prev_gpu_pct=82,
               .cpu_temp=50, .gpu_temp=50};
    for (int i = 0; i < 4; i++) {
        obs.cpu_util = obs.gpu_util = 0.1f;
        profile_update(light, &obs, i);
        obs.cpu_util = obs.gpu_util = 0.96f;
        profile_update(busy, &obs, i + 4);
    }
    State st;
    state_defaults(&st);
    DeviceContext ctx = {-1, -1, -1, -1, -1, -1};
    int idx = encode_action(net, 60, 65), out, cpu, gpu;
    adaptive_action(&cfg, &st, net, &obs, ctx, light, 1, idx, &out, &cpu, &gpu);
    assert(cpu == 54 && gpu == 59 && out == idx);
    adaptive_action(&cfg, &st, net, &obs, ctx, busy, 1, idx, &out, &cpu, &gpu);
    assert(cpu == 66 && gpu == 71 && out == idx);
    ctx.io_pressure = 22;
    assert(context_busy(&cfg, ctx));
    adaptive_action(&cfg, &st, net, &obs, ctx, busy, 0, idx, &out, &cpu, &gpu);
    assert(cpu == 60 && gpu == 65);
    ctx.io_pressure = 0;
    ctx.battery_pct = 12;
    ctx.charging = 0;
    adaptive_action(&cfg, &st, net, &obs, ctx, busy, 0, idx, &out, &cpu, &gpu);
    assert(cpu == 57 && gpu == 62);
    ctx.charging = 1;
    obs.cpu_util = obs.gpu_util = 0.1f;
    assert(adaptive_action(&cfg, &st, net, &obs, ctx, light, 0, idx, &out, &cpu, &gpu));
    idx = encode_action(net, 100, 100);
    ctx.battery_temp_decic = 420;
    adaptive_action(&cfg, &st, net, &obs, ctx, busy, 0, idx, &out, &cpu, &gpu);
    assert(cpu <= 75 && gpu <= 70 && context_busy(&cfg, ctx));
    ctx.battery_temp_decic = 350;
    obs.cpu_util = obs.gpu_util = 1;
    for (int i = 0; i < 12; i++) {
        obs.cpu_temp = i < 3 ? 92 : 50;
        assert(!adaptive_action(&cfg, &st, net, &obs, ctx, busy, 0, idx, &out, &cpu, &gpu));
        assert(cpu == 30 && gpu == 30);
    }
    for (int i = 2; i <= PROFILE_COUNT; i++)
        profile_find(&db, i, 1)->last_step = i + 10;
    assert(!profile_find(&db, app_key("com.example.light"), 0));
    assert(profile_find(&db, app_key("com.example.busy"), 0) == busy);
    if (snapshot) {
        Profiles restored = {0};
        assert(profiles_save(snapshot, &db) == 0);
        profiles_load(snapshot, &restored);
        Profile *saved = profile_find(&restored, app_key("com.example.busy"), 0);
        assert(saved && saved->samples == 4 && saved->cpu == busy->cpu && saved->gpu == busy->gpu);
    }
}

static void test_load_guards(const Net *net, Cfg cfg) {
    /* A short dip after boosting should not immediately undo the boost. */
    assert(load_feedback(82, 92, 79.f / 92, -1) == 88);
    assert(load_feedback(50, 30, 29.f / 30, -1) == 34);
    assert(load_feedback(50, 30, .98f, -1) == 55);
    assert(load_feedback(50, 30, .95f, 15) == 50);
    assert(load_feedback(30, 92, .20f, -1) == 30);
    for (int prev = 30; prev <= 100; ++prev) {
        for (int pct = 65; pct <= 90; ++pct) {
            float u = pct / 100.f;
            int before = (int)roundf(prev * u / .96f);
            if (u >= .90f) before = prev;
            int after = load_feedback(30, prev, u, -1);
            assert(after >= before && after <= prev && after <= (before < 30 ? 30 : before) + 6);
        }
    }
    DeviceContext ctx = {80, 300, 0, 0, 0, 0};
    Obs obs = {.cpu_valid=1, .gpu_valid=1, .cpu_temp_valid=1, .gpu_temp_valid=1,
               .cpu_util=1, .gpu_util=1, .busiest_core=1, .cpu_temp=52, .gpu_temp=52};
    int idx = encode_action(net, 45, 50), out, cpu, gpu;
    State st;
    for (int i = 0; i < 8; ++i) {
        state_defaults(&st);
        st.prev_cpu = st.prev_gpu = 50;
        DeviceContext c = ctx;
        Obs o = obs;
        if (i == 1) c.battery_pct = 10;
        if (i == 2) c.io_pressure = 10;
        if (i == 3) c.mem_pressure = 10;
        if (i == 4) c.battery_temp_decic = 420;
        if (i == 5) o.cpu_temp_valid = 0;
        if (i == 6) o.gpu_temp = 75;
        adaptive_action(&cfg, &st, net, &o, c, NULL, i == 7, idx, &out, &cpu, &gpu);
        if (!i) assert(cpu == 75 && gpu == 75);
        else assert(cpu <= 45 && gpu <= 50);
    }
    st.prev_cpu = 71;
    st.prev_gpu = 86;
    obs.cpu_valid = obs.gpu_valid = 0;
    adaptive_action(&cfg, &st, net, &obs, ctx, NULL, 0, idx, &out, &cpu, &gpu);
    assert(cpu == 71 && gpu == 86);
    obs.gpu_temp = 81;
    adaptive_action(&cfg, &st, net, &obs, ctx, NULL, 0, idx, &out, &cpu, &gpu);
    assert(cpu == 71 && gpu <= 70);
}

static void test_experience(Net *net, Net *target, Cfg cfg) {
    FILE *f = tmpfile();
    assert(f);
    Store s;
    assert(!store_read(f, &s, MAX_REPLAY));
    Trans t = {0};
    t.x[17] = t.x2[17] = 1;
    t.a = 3;
    for (int i = 0; i < MAX_REPLAY + 4 * ARCHIVE_PER_SCENE + 600; i++) {
        t.x[2] = (i & 1) ? .7f : .2f;
        t.x[3] = (i & 2) ? .7f : .2f;
        assert(store_append(f, &s, &t, net->n_actions));
    }
    rewind(f);
    assert(store_read(f, &s, MAX_REPLAY));
    assert(recent_count(&s) == 512 && archive_count(&s) == 4096);
    assert(!fseek(f, 0, SEEK_END));
    assert(ftell(f) == sizeof(Store) + 4608 * sizeof(Record));
    for (int i = 0; i < 4; i++) {
        assert(read_slot(f, MAX_REPLAY + i * ARCHIVE_PER_SCENE, &t, net->n_actions));
        assert(workload(t.x[2], t.x[3]) == i);
    }
    t.x[2] = NAN;
    assert(!store_append(f, &s, &t, net->n_actions));
    Replay batch;
    assert(store_batch(f, &s, net, target, &cfg, &batch));
    assert(batch.count == cfg.batch);
    fclose(f);
    cfg.eps = 1;
    int best = greedy_action(net, t.x2), ng = net->n_gpu;
    for (int i = 0; i < 100; i++) {
        int a = choose_action(net, &cfg, t.x2);
        assert(abs(best/ng - a/ng) + abs(best%ng - a%ng) <= 1);
    }
}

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
    Replay replay = {0};
    replay_init(&replay, MAX_REPLAY);
    Trans *rep = replay.items;
    replay.count = MAX_REPLAY;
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
    for (int i = 0; i < count; i++) learn_once(net, target, cfg, &replay);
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
    test_experience(&net, &target, cfg);
    test_load_guards(&net, cfg);
    int rc = load_step(&net, cfg);
    test_adaptive(&net, cfg, argc == 4 ? argv[3] : NULL);
    if (!rc && argc == 4) {
        int count = atoi(argv[2]);
        rc = count > 0 ? bench(&net, &target, &cfg, count, argv[3]) : 1;
    }
    net_free(&net);
    net_free(&target);
    return rc;
}
