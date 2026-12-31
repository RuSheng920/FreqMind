#ifndef FREQMIND_ADAPTIVE_H
#define FREQMIND_ADAPTIVE_H

#define PROFILE_COUNT 256
#define PROFILE_VERSION 0x46504132u

typedef struct {
    unsigned long long key;
    int last_step, samples;
    int cpu_count, gpu_count;
    float cpu, gpu;
} Profile;

typedef struct {
    unsigned version;
    Profile slots[PROFILE_COUNT];
    Profile scenes[PROFILE_COUNT][SCENES];
} Profiles;

static unsigned long long app_key(const char *s) {
    if (!s || !*s || !strchr(s, '.') || strlen(s) > 255) return 0;
    unsigned long long key = 14695981039346656037ULL;
    for (const char *p = s; *p; p++) {
        int letter = (*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z');
        if (!letter && (p == s || (*p != '_' && *p != '.' && (*p < '0' || *p > '9')))) return 0;
        if (*p == '.' && (!p[1] || p[1] == '.')) return 0;
        key = (key ^ (unsigned char)*p) * 1099511628211ULL;
    }
    return key;
}

static int profile_valid(const Profile *p) {
    return p->cpu >= 0 && p->cpu <= 100 && p->gpu >= 0 && p->gpu <= 100 &&
           p->samples >= 0 && p->samples <= 1000000 && p->cpu_count >= 0 &&
           p->gpu_count >= 0 && p->cpu_count <= p->samples && p->gpu_count <= p->samples;
}

static void profiles_load(const char *path, Profiles *db) {
    FILE *f = fopen(path, "rb");
    if (!f) return;
    unsigned version;
    if (fread(&version, sizeof version, 1, f) != 1) { fclose(f); return; }
    rewind(f);
    if (version == PROFILE_VERSION) {
        if (fread(db, sizeof *db, 1, f) != 1) memset(db, 0, sizeof *db);
    } else if (version == 0x46504131u) {
        struct { unsigned version; Profile slots[32]; } old;
        if (fread(&old, sizeof old, 1, f) == 1) memcpy(db->slots, old.slots, sizeof old.slots);
    }
    fclose(f);
    for (int i = 0; i < PROFILE_COUNT; ++i) {
        Profile *p = db->slots + i;
        if (!profile_valid(p)) memset(p, 0, sizeof *p);
        for (int j = 0; j < SCENES; j++) {
            Profile *q = &db->scenes[i][j];
            if (!p->key || q->key != p->key || !profile_valid(q)) memset(q, 0, sizeof *q);
        }
    }
}

/* Update only the changed aggregate and scene after the initial snapshot. */
static int profiles_save(const char *path, Profiles *db) {
    char tmp[720];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    db->version = PROFILE_VERSION;
    int ok = fwrite(db, sizeof *db, 1, f) == 1;
    if (fclose(f) || !ok || replace_file(tmp, path)) { remove(tmp); return -1; }
    return 0;
}

static int profile_store(const char *path, Profiles *db, Profile *p) {
    if (db->version != PROFILE_VERSION) return profiles_save(path, db);
    FILE *f = fopen(path, "r+b");
    if (!f) return -1;
    int i = (int)(p - db->slots);
    int ok = !fseek(f, (long)((char *)p - (char *)db), SEEK_SET) &&
             fwrite(p, sizeof *p, 1, f) == 1 &&
             !fseek(f, (long)((char *)db->scenes[i] - (char *)db), SEEK_SET) &&
             fwrite(db->scenes[i], sizeof db->scenes[i], 1, f) == 1;
    return fclose(f) || !ok ? -1 : 0;
}

static Profile *profile_find(Profiles *db, unsigned long long key, int create) {
    if (!key) return NULL;
    Profile *slot = db->slots;
    for (int i = 0; i < PROFILE_COUNT; i++) {
        Profile *p = &db->slots[i];
        if (p->key == key) return p;
        if (!p->key || (slot->key && p->last_step < slot->last_step)) slot = p;
    }
    if (!create) return NULL;
    memset(db->scenes[slot - db->slots], 0, sizeof db->scenes[0]);
    memset(slot, 0, sizeof *slot);
    slot->key = key;
    return slot;
}

static void demand_update(float *avg, int *count, float util, int cap) {
    float demand = clip01(util) * cap;
    *avg = *count ? *avg + (demand - *avg) * 0.125f : demand;
    if (*count < 1000000) (*count)++;
}

static void profile_update(Profile *p, const Obs *o, int step) {
    if (o->cpu_valid) demand_update(&p->cpu, &p->cpu_count, o->cpu_util, o->prev_cpu_pct);
    if (o->gpu_valid) demand_update(&p->gpu, &p->gpu_count, o->gpu_util, o->prev_gpu_pct);
    p->last_step = step;
    if (p->samples < 1000000) p->samples++;
}

static int low_battery(DeviceContext c) {
    return c.charging == 0 && c.battery_pct >= 0 && c.battery_pct <= 15;
}

static int context_busy(const Cfg *cfg, DeviceContext c) {
    return c.mem_pressure >= 20 || c.io_pressure >= 20 || c.cpu_pressure >= 50 ||
           c.battery_temp_decic >= cfg->battery_limit_decic || (low_battery(c) && c.battery_pct <= 5);
}

static int fine_cap(const Cfg *cfg, int base, int prev, int valid, float util, int count, float avg,
                    int pressure, DeviceContext c, int switched) {
    int delta = 0;
    if (valid && count >= 4) {
        float demand = switched ? avg : (avg + util * prev) * 0.5f;
        delta = (int)roundf((demand / 0.8f - base) * 0.25f);
        if (!switched && util >= 0.97f && base <= prev) delta = 5;
    }
    if (!switched && valid && pressure >= 15 && util >= 0.65f && delta < 3) delta = 3;
    if ((c.io_pressure >= 10 || c.mem_pressure >= 10) && delta > 0) delta = 0;
    if (low_battery(c) && delta > -3) delta = -3;
    if (c.battery_temp_decic >= cfg->battery_limit_decic) delta = -6;
    if (delta > 6) delta = 6;
    if (delta < -6) delta = -6;
    int target = base + delta;
    if (valid && count >= 4 && !switched && abs(target - prev) <= 1 &&
        abs(prev - base) <= 6 && util < 0.97f && pressure < 15 &&
        !low_battery(c) && !context_busy(cfg, c)) return prev;
    return target;
}

static int bound_cap(int value, int prev, int lo, int hi, int limit) {
    if (value > prev + limit) value = prev + limit;
    if (value < prev - limit) value = prev - limit;
    if (value < lo) value = lo;
    return value > hi ? hi : value;
}

/* At saturation util * cap is only a lower bound. Probe higher while
 * saturated, then keep a little headroom without chasing the last grid point. */
static int load_feedback(int target, int prev, float util, int pressure) {
    int floor = (int)roundf(util * prev / .96f);
    if (util >= .98f) floor = prev + (prev < 70 ? 25 : 10);
    else if (util >= .90f && floor < prev) floor = prev;
    /* Avoid alternating between adjacent actions at a stable load. */
    if (pressure < 15 && util >= .80f && util <= .90f && target > prev) return prev;
    /* When load is measurable, aim for 15% headroom on a downshift.
     * Add at most six points to the old floor and never turn a downshift
     * into a boost. Leave saturation and CPU pressure to the fast path. */
    if (pressure < 15 && util >= .65f && util < .98f) {
        int balanced = (int)roundf(util * prev / .85f);
        if (target < prev && floor < prev) {
            int hold = balanced < prev ? balanced : prev;
            floor = hold < floor + 6 ? hold : floor + 6;
        }
        /* A small rise just below saturation need not cost a whole level. */
        if (target > prev && util > .90f && target > balanced) target = balanced;
    }
    return target < floor ? floor : target;
}

static int adaptive_action(const Cfg *cfg, State *st, const Net *net, const Obs *o,
                           DeviceContext c, const Profile *p, int switched,
                           int idx, int *out, int *cpu, int *gpu) {
    int pc = st->prev_cpu, pg = st->prev_gpu;
    float temp = fmaxf(o->cpu_temp, o->gpu_temp);
    int hard = st->cooldown > 0 || temp >= cfg->temp_hard;
    shield_apply(cfg, st, o->cpu_temp, o->gpu_temp, idx, net, out, cpu, gpu);
    if (hard) return 0;
    int soft = temp >= cfg->temp_soft || c.battery_temp_decic >= cfg->battery_limit_decic;
    int cc = fine_cap(cfg, *cpu, pc, o->cpu_valid, o->cpu_util, p ? p->cpu_count : 0,
                      p ? p->cpu : 0, c.cpu_pressure, c, switched);
    int gc = fine_cap(cfg, *gpu, pg, o->gpu_valid, o->gpu_util, p ? p->gpu_count : 0,
                      p ? p->gpu : 0, -1, c, switched);
    if (!switched && o->cpu_temp_valid && temp < cfg->assist_limit &&
        !context_busy(cfg, c) && !low_battery(c) && c.io_pressure < 10 && c.mem_pressure < 10) {
        if (o->cpu_valid) {
            cc = load_feedback(cc, pc, o->cpu_util, c.cpu_pressure);
            /* A single busy core can look idle in the all-CPU average.
             * Leave the network input and the demand profile unchanged. */
            if (o->busiest_core >= .95f && cc < 60) cc = 60;
            else if (o->busiest_core >= .80f && cc < pc && cc < 60)
                cc = pc < 60 ? pc : 60;
        }
        if (o->gpu_valid) gc = load_feedback(gc, pg, o->gpu_util, -1);
    }
    /* A fine-tuned cap may lie between grid points. Do not round it away
     * on a missing sample. Thermal bounds still take precedence. */
    if (!o->cpu_valid) cc = pc;
    if (!o->gpu_valid) gc = pg;
    st->prev_cpu = *cpu = bound_cap(cc, pc, net->cpu_levels[0],
        soft ? cfg->soft_cpu : net->cpu_levels[net->n_cpu - 1], cfg->max_switch);
    st->prev_gpu = *gpu = bound_cap(gc, pg, net->gpu_levels[0],
        soft ? cfg->soft_gpu : net->gpu_levels[net->n_gpu - 1], cfg->max_switch);
    *out = encode_action(net, *cpu, *gpu);
    return !switched && !soft && !context_busy(cfg, c) && c.cpu_pressure < 15 &&
           o->cpu_valid && o->gpu_valid && o->busiest_core < .80f &&
           o->cpu_util < 0.25f && o->gpu_util < 0.2f &&
           (low_battery(c) || (p && p->cpu_count >= 4 && p->gpu_count >= 4 &&
                               p->cpu < 15 && p->gpu < 12));
}

#endif
