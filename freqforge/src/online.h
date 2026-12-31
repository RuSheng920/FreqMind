/* Applies only to training. Never change the policy's shield or reward thresholds. */
static int training_too_hot(const State *st, const Obs *o) {
    const char *value = getenv("FREQFORGE_TRAIN_TEMP_C");
    if (value && !strcmp(value, "off")) return 0;
    int limit = temperature_setting(value, 40, 80);
    return st->cooldown > 0 || fmaxf(o->cpu_temp, o->gpu_temp) >= limit;
}

/* No exploration on the first frame, on a low battery or near a thermal limit.
 * Device rates in policy.txt are reference values, not progress counters. */
static void schedule_rates(Cfg *cfg, State *st, const Profile *p, const Obs *o, DeviceContext ctx) {
    int seen = p ? p->samples : 0;
    float mismatch = p ? fmaxf(fabsf(p->cpu - o->cpu_util * o->prev_cpu_pct),
                               fabsf(p->gpu - o->gpu_util * o->prev_gpu_pct)) : 0;
    int change = seen >= 16 && mismatch >= 25;
    float factor = seen < 32 || change ? 1.f : seen < 256 ? .5f : .25f;
    cfg->lr = cfg->learn ? fminf(4e-6f, cfg->lr * factor) : 0;
    cfg->eps = cfg->learn && st->have_last && !st->cooldown && !low_battery(ctx) &&
               fmaxf(o->cpu_temp, o->gpu_temp) < cfg->assist_limit ?
               fminf(.01f, cfg->eps * factor) : 0;
    st->active_lr = cfg->lr;
    st->active_eps = cfg->eps;
}

static int collect_batch(const Paths *p, Net *net, Net *target, Cfg *cfg, State *st,
                         const Trans *item, Replay *batch) {
    FILE *f = fopen(p->replay, "r+b");
    if (!f && errno == ENOENT) f = fopen(p->replay, "w+b");
    if (!f) return -1;
    Store s;
    store_read(f, &s, cfg->replay_size);
    if (!store_append(f, &s, item, net->n_actions)) { fclose(f); return -1; }
    st->train_samples++;
    st->reward_ema = st->train_samples == 1 ? item->r : .95f * st->reward_ema + .05f * item->r;
    int due = !(st->train_samples % cfg->learn_every) &&
              store_batch(f, &s, net, target, cfg, batch);
    return fclose(f) ? -1 : due;
}

/* Called only after rejecting a corrupt snapshot or a divergent candidate.
 * A damaged stable file is never allowed to leave partial Adam state. */
static int restore_checked(const Paths *p, Net *net, Net *target, State *st) {
    if (load_live(p->stable, net, target)) {
        net_free(net); net_free(target);
        Cfg ref;
        cfg_defaults(&ref);
        if (parse_policy(p->ai_policy, NULL, net, target, &ref)) return 0;
    }
    st->rollbacks++;
    st->have_last = 0;
    st->active_lr = st->active_eps = st->weight_drift = st->td_mae = 0;
    strcpy(st->train_reason, "rollback");
    if (net->adam_t) return !save_live(p->live, net, target);
    return remove(p->live) == 0 || errno == ENOENT;
}

static int checked_update(const Paths *p, Net *net, Net *target, Cfg *cfg, State *st,
                          const Replay *batch, const float *x) {
    Net base, unused;
    Cfg ref;
    cfg_defaults(&ref);
    if (parse_policy(p->ai_policy, NULL, &base, &unused, &ref)) return 0;
    net_free(&unused);
    float error = 0;
    for (int i = 0; i < batch->count; i++)
        error += td_error(net, target, cfg, &batch->items[i]);
    error /= batch->count;
    st->policy_checks++;
    st->policy_diff += greedy_action(&base, x) != greedy_action(net, x);
    learn_once(net, target, cfg, batch);
    float drift = 0;
    int ok = error >= 0 && error <= 8;
    for (int k = 0; k < NPARAM; k++) for (int i = 0; i < net->n[k]; i++) {
        float delta = fabsf(net->w[k][i] - base.w[k][i]);
        if (!(delta <= .02f) || !isfinite(net->m[k][i]) || !isfinite(net->v[k][i])) ok = 0;
        drift = fmaxf(drift, delta);
    }
    net_free(&base);
    if (!ok) return restore_checked(p, net, target, st);
    st->td_mae = error;
    st->weight_drift = drift;
    if (cfg->target_sync > 0 && st->train_samples % cfg->target_sync < cfg->learn_every)
        net_copy(target, net);
    if (save_live(p->live, net, target)) return 0;
    if ((net->adam_t == 1 || net->adam_t % 50 == 0) && drift < .01f && error < 2.f)
        return !save_live(p->stable, net, target);
    return 1;
}

static long file_bytes(const char *path) {
    struct stat s;
    return stat(path, &s) == 0 ? (long)s.st_size : 0;
}

static int online_status(const Paths *p, const State *st, const Cfg *cfg) {
    Store s;
    FILE *f = fopen(p->replay, "rb");
    store_read(f, &s, cfg->replay_size);
    if (f) fclose(f);
    Profiles db = {0};
    profiles_load(p->profiles, &db);
    int apps = 0, scenes = 0;
    for (int i = 0; i < PROFILE_COUNT; i++) {
        apps += db.slots[i].key != 0;
        for (int j = 0; j < SCENES; j++) scenes += db.scenes[i][j].samples > 0;
    }
    printf("train_reason=%s\ntrain_samples=%d\ninvalid_samples=%d\nscene=%d\n"
           "profile_apps=%d\nprofile_scenes=%d\narchive=%u\narchive_capacity=%d\n"
           "active_lr=%.8f\nactive_eps_pct=%.3f\nexplorations=%d\n"
           "td_mae=%.5f\nreward_ema=%.5f\nweight_drift=%.8f\nrollbacks=%d\n"
           "policy_diff=%d\npolicy_checks=%d\ntraining_bytes=%ld\n",
           st->train_reason, st->train_samples, st->invalid_samples, st->scene,
           apps, scenes, archive_count(&s), SCENES * ARCHIVE_PER_SCENE,
           st->active_lr, st->active_eps * 100, st->explorations,
           st->td_mae, st->reward_ema, st->weight_drift, st->rollbacks,
           st->policy_diff, st->policy_checks,
           file_bytes(p->statef) + file_bytes(p->replay) + file_bytes(p->profiles) +
           file_bytes(p->live) + file_bytes(p->stable));
    return recent_count(&s);
}
