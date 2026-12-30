/* One bounded file. Evictions from the recent ring go into one of four
 * independent long-term rings so a long idle period cannot evict every burst.
 * The header and each slot carry a simple torn-write check. */
#define STORE_MAGIC 0x46523231u
typedef struct {
    unsigned magic, capacity, recent, older[SCENES], check;
} Store;
typedef struct { Trans t; unsigned check; } Record;

static unsigned record_check(const void *data, size_t length) {
    const unsigned char *p = data;
    unsigned v = 5381u;
    while (length--) v = ((v << 5) + v) ^ *p++;
    return v;
}

static int workload(float cpu, float gpu) {
    return (cpu >= .38f) + 2 * (gpu >= .35f);
}

static int usable(const Trans *t, int actions) {
    if (t->a < 0 || t->a >= actions || !(fabsf(t->r) <= 10) || t->done != 0) return 0;
    for (int i = 0; i < FEAT_DIM; i++)
        if (!(fabsf(t->x[i]) <= 3 && fabsf(t->x2[i]) <= 3)) return 0;
    return t->x[17] == 1 && t->x2[17] == 1;
}

static int store_read(FILE *f, Store *s, int cap) {
    Store h;
    memset(s, 0, sizeof *s);
    s->capacity = cap;
    s->magic = STORE_MAGIC;
    if (!f || fread(&h, sizeof h, 1, f) != 1 || h.magic != STORE_MAGIC ||
        h.capacity != (unsigned)cap || h.check != record_check(&h, offsetof(Store, check))) return 0;
    unsigned slots = h.recent < h.capacity ? h.recent : h.capacity;
    for (int i = 0; i < SCENES; i++) if (h.older[i]) {
        unsigned n = h.older[i] < ARCHIVE_PER_SCENE ? h.older[i] : ARCHIVE_PER_SCENE;
        slots = h.capacity + i * ARCHIVE_PER_SCENE + n;
    }
    if (fseek(f, 0, SEEK_END) || ftell(f) < (long)(sizeof h + slots * sizeof(Record))) return 0;
    *s = h;
    return 1;
}

static unsigned recent_count(const Store *s) {
    return s->recent < s->capacity ? s->recent : s->capacity;
}

static unsigned archive_count(const Store *s) {
    unsigned n = 0;
    for (int i = 0; i < SCENES; i++)
        n += s->older[i] < ARCHIVE_PER_SCENE ? s->older[i] : ARCHIVE_PER_SCENE;
    return n;
}

static int read_slot(FILE *f, unsigned slot, Trans *t, int actions) {
    Record r;
    if (fseek(f, (long)(sizeof(Store) + slot * sizeof r), SEEK_SET) ||
        fread(&r, sizeof r, 1, f) != 1 ||
        r.check != record_check(&r.t, sizeof r.t) || !usable(&r.t, actions)) return 0;
    *t = r.t;
    return 1;
}

static int write_slot(FILE *f, unsigned slot, const Trans *t) {
    Record r = {*t, record_check(t, sizeof *t)};
    return !fseek(f, (long)(sizeof(Store) + slot * sizeof r), SEEK_SET) &&
           fwrite(&r, sizeof r, 1, f) == 1;
}

static int store_append(FILE *f, Store *s, const Trans *t, int actions) {
    unsigned slot = s->recent % s->capacity;
    Trans old;
    if (!usable(t, actions)) return 0;
    if (s->recent >= s->capacity && read_slot(f, slot, &old, actions)) {
        int i = workload(old.x[2], old.x[3]);
        unsigned pos = s->capacity + i * ARCHIVE_PER_SCENE + s->older[i] % ARCHIVE_PER_SCENE;
        if (!write_slot(f, pos, &old)) return 0;
        s->older[i]++;
    }
    if (!write_slot(f, slot, t)) return 0;
    s->recent++;
    s->check = record_check(s, offsetof(Store, check));
    return !fseek(f, 0, SEEK_SET) && fwrite(s, sizeof *s, 1, f) == 1 && !fflush(f);
}

static float td_target(const Net *net, const Net *target, const Cfg *cfg, const Trans *t) {
    float qo[MAX_ACTIONS], qt[MAX_ACTIONS];
    net_forward(net, t->x2, qo);
    net_forward(target, t->x2, qt);
    int a = 0;
    for (int j = 1; j < net->n_actions; j++) if (qo[j] > qo[a]) a = j;
    return t->r + cfg->gamma * qt[a] * (1 - t->done);
}

static float td_error(const Net *net, const Net *target, const Cfg *cfg, const Trans *t) {
    float q[MAX_ACTIONS];
    net_forward(net, t->x, q);
    return fabsf(q[t->a] - td_target(net, target, cfg, t));
}

/* Draw 3/4 recent, 1/4 uniform by non-empty scene. Only one in eight
 * draws uses a two-candidate TD tournament to limit outlier bias. */
static int store_batch(FILE *f, const Store *s, const Net *net, const Net *target,
                       const Cfg *cfg, Replay *out) {
    int scenes[SCENES], n = 0;
    for (int i = 0; i < SCENES; i++) if (s->older[i]) scenes[n++] = i;
    unsigned recent = recent_count(s);
    replay_init(out, cfg->batch);
    if (recent < (unsigned)cfg->batch) return 0;
    for (int i = 0; i < cfg->batch; i++) {
        unsigned start = 0, len = recent;
        if (n && i % 4 == 3) {
            int scene = scenes[rand() % n];
            start = s->capacity + scene * ARCHIVE_PER_SCENE;
            len = s->older[scene] < ARCHIVE_PER_SCENE ? s->older[scene] : ARCHIVE_PER_SCENE;
        }
        Trans t, other;
        int ok = 0;
        for (int j = 0; j < 4 && !ok; j++)
            ok = read_slot(f, start + rand() % len, &t, net->n_actions);
        if (!ok && !read_slot(f, (s->recent - 1) % s->capacity, &t, net->n_actions)) return 0;
        if (i % 8 == 0 && read_slot(f, start + rand() % len, &other, net->n_actions) &&
            td_error(net, target, cfg, &other) > td_error(net, target, cfg, &t)) t = other;
        replay_append(out, &t);
    }
    return 1;
}
