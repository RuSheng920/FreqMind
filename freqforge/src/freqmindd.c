/* freqmindd.c — FreqMind 设备端策略运行时（C99，无第三方依赖）
 *
 * 职责：
 *   1. 读 ai/policy.txt（numpy 训练导出的 D3QN 权重 + 超参）
 *   2. 采遥测（/proc/stat、thermal、kgsl、cpufreq）→ 18 维特征（与 freqmind/features.py 一致）
 *   3. Dueling Double DQN 前向 → ε-greedy 选动作 → 安全层 clamp → 输出 "cpu_pct gpu_pct"
 *   4. 在线学习：TD 目标（Double）+ Dueling 反传 + Adam，权重/目标网/replay 持久化
 *
 * 子命令：
 *   step            执行一步：打印 "cpu_pct gpu_pct"（供 freqforge 捕获）
 *   status          打印当前状态
 *   thermal         固定模式只读温度与冷却决策，不加载模型或写训练状态
 *   reset           清空在线状态（保留 ai/policy.txt）
 *   selftest [N]    合成遥测跑 N 步，不碰 sysfs（host 上验证用）
 *
 * 退出码：0 正常；2 权重文件缺失/损坏；3 状态目录不可写。
 */
#define _POSIX_C_SOURCE 200809L
#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/types.h>
#include "device_context.h"

#define FEAT_DIM 18
#define MAX_HIDDEN 128
#define MAX_ACTIONS 64
#define MAX_LEVELS 16
#define MAX_CORES 16
#define MAX_REPLAY 512
#define SCENES 4
#define ARCHIVE_PER_SCENE 1024
#define MIN_LEARN_EVERY 4  /* 只限制在线反传频率，推理仍逐轮执行 */
#define NPARAM 6
#define LIVE_MAGIC 0x464D4431 /* "FMD1" */

typedef struct {
    float lr, gamma, eps;
    int batch, target_sync;
    float temp_soft, temp_hard;
    int battery_limit_decic, assist_limit;
    int soft_cpu, soft_gpu, min_cpu, min_gpu, max_switch;
    float w_perf, w_energy, w_lat, w_thermal, w_switch;
    int learn, learn_every, replay_size;
} Cfg;

static void cfg_defaults(Cfg *c) {
    c->lr = 0.000002f; c->gamma = 0.35f; c->eps = 0.005f;
    c->batch = 16; c->target_sync = 200;
    c->temp_soft = 80.0f; c->temp_hard = 92.0f;
    c->battery_limit_decic = 420; c->assist_limit = 75;
    c->soft_cpu = 75; c->soft_gpu = 70;
    c->min_cpu = 25; c->min_gpu = 25; c->max_switch = 60;
    c->w_perf = 1.0f; c->w_energy = 1.0f; c->w_lat = 0.4f;
    c->w_thermal = 0.6f; c->w_switch = 0.05f;
    c->learn = 1; c->learn_every = MIN_LEARN_EVERY; c->replay_size = MAX_REPLAY;
}

typedef struct {
    int d_in, hidden, n_actions, dueling;
    int n_cpu, cpu_levels[MAX_LEVELS];
    int n_gpu, gpu_levels[MAX_LEVELS];
    float *w[NPARAM], *m[NPARAM], *v[NPARAM];
    int n[NPARAM];
    int adam_t;
} Net;

typedef struct {
    float cpu_util, gpu_util, cpu_temp, gpu_temp;
    float busiest_core;
    float cpu_freq_ratio, gpu_freq_ratio, gpu_mem_ratio;
    float cpu_power, gpu_power;
    int prev_cpu_pct, prev_gpu_pct;
    int cpu_valid, gpu_valid, cpu_temp_valid, gpu_temp_valid;
} Obs;

typedef struct {
    int steps, hot_streak, cooldown, prev_cpu, prev_gpu;
    int last_action, last_act_cpu, last_act_gpu;
    int last_obs_prev_cpu, last_obs_prev_gpu;
    int have_last, train_samples;
    float last_x[FEAT_DIM];
    float p_util_c, p_util_g;
    double stat_total, stat_idle;
    double core_total[MAX_CORES], core_idle[MAX_CORES];
    unsigned long long app;
    int profile_samples, extra_delay, deferred;
    int invalid_samples, scene, explorations, rollbacks, policy_diff, policy_checks;
    float active_lr, active_eps, td_mae, reward_ema, weight_drift;
    char train_reason[24];
} State;

typedef struct {
    float x[FEAT_DIM], x2[FEAT_DIM];
    int a;
    float r;
    int done;
} Trans;

typedef struct {
    Trans items[MAX_REPLAY];
    int count;
    int head;
    int capacity;
} Replay;

typedef struct {
    char root[512];
    char ai_policy[600];
    char state_dir[600];
    char live[700];
    char replay[700];
    char statef[700];
    char profiles[700], stable[700];
} Paths;

static void paths_init(Paths *p, const char *root) {
    snprintf(p->root, sizeof p->root, "%s", root);
    snprintf(p->ai_policy, sizeof p->ai_policy, "%s/ai/policy.txt", root);
    snprintf(p->state_dir, sizeof p->state_dir, "%s/state/ai", root);
    snprintf(p->live, sizeof p->live, "%s/live.bin", p->state_dir);
    snprintf(p->replay, sizeof p->replay, "%s/replay.bin", p->state_dir);
    snprintf(p->statef, sizeof p->statef, "%s/state.txt", p->state_dir);
    snprintf(p->stable, sizeof p->stable, "%s/stable.bin", p->state_dir);
    snprintf(p->profiles, sizeof p->profiles, "%s/profiles.bin", p->state_dir);
}

static void mkdir_one(const char *path) {
#ifdef _WIN32
    _mkdir(path);
#else
    mkdir(path, 0755);
#endif
}

static void mkdir_p(const char *path) {
    char tmp[600];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *q = tmp + 1; *q; q++) {
        if (*q == '/') { *q = 0; mkdir_one(tmp); *q = '/'; }
    }
    mkdir_one(tmp);
}

/* ---------------- 网络 ---------------- */

static void net_free(Net *n) {
    for (int k = 0; k < NPARAM; k++) {
        free(n->w[k]); free(n->m[k]); free(n->v[k]);
        n->w[k] = n->m[k] = n->v[k] = NULL;
    }
}

static int net_alloc(Net *net, int d_in, int hidden, int n_actions, int dueling, int optimizer) {
    memset(net, 0, sizeof *net);
    net->d_in = d_in; net->hidden = hidden;
    net->n_actions = n_actions; net->dueling = dueling;
    net->n[0] = d_in * hidden;
    net->n[1] = hidden;
    net->n[2] = hidden;
    net->n[3] = 1;
    net->n[4] = hidden * n_actions;
    net->n[5] = n_actions;
    for (int k = 0; k < NPARAM; k++) {
        net->w[k] = (float *)calloc((size_t)net->n[k], sizeof(float));
        if (optimizer) {
            net->m[k] = (float *)calloc((size_t)net->n[k], sizeof(float));
            net->v[k] = (float *)calloc((size_t)net->n[k], sizeof(float));
        }
        if (!net->w[k] || (optimizer && (!net->m[k] || !net->v[k]))) { net_free(net); return -1; }
    }
    return 0;
}

static void net_copy(Net *dst, const Net *src) {
    for (int k = 0; k < NPARAM; k++)
        memcpy(dst->w[k], src->w[k], (size_t)src->n[k] * sizeof(float));
}

static int param_index(const char *name) {
    if (!strcmp(name, "W1")) return 0;
    if (!strcmp(name, "b1")) return 1;
    if (!strcmp(name, "Wv")) return 2;
    if (!strcmp(name, "bv")) return 3;
    if (!strcmp(name, "Wa") || !strcmp(name, "W2")) return 4;
    if (!strcmp(name, "ba") || !strcmp(name, "b2")) return 5;
    return -1;
}

static int load_live(const char *path, Net *net, Net *target);

/* v1 的超参与档位均在权重之前。有完整快照时跳过数千次文本浮点转换。 */
static int parse_policy(const char *path, const char *live, Net *net, Net *target, Cfg *cfg) {
    FILE *f = fopen(path, "r");
    if (!f) return -2;
    char tok[128];
    if (fscanf(f, "%127s", tok) != 1 || strcmp(tok, "freqmind-policy") != 0) { fclose(f); return -2; }
    if (fscanf(f, "%127s", tok) != 1 || strcmp(tok, "v1") != 0) { fclose(f); return -2; }

    int d_in = 0, hidden = 0, n_actions = 0, dueling = 1, allocated = 0;
    int n_cpu = 0, n_gpu = 0, have_target = 0;
    int cpu_lv[MAX_LEVELS], gpu_lv[MAX_LEVELS];

    while (fscanf(f, "%127s", tok) == 1) {
        if (!strcmp(tok, "feature_dim")) { if (fscanf(f, "%d", &d_in) != 1) break; }
        else if (!strcmp(tok, "hidden")) { if (fscanf(f, "%d", &hidden) != 1) break; }
        else if (!strcmp(tok, "n_actions")) { if (fscanf(f, "%d", &n_actions) != 1) break; }
        else if (!strcmp(tok, "dueling")) { if (fscanf(f, "%d", &dueling) != 1) break; }
        else if (!strcmp(tok, "cpu_levels")) {
            if (fscanf(f, "%d", &n_cpu) != 1) break;
            if (n_cpu <= 0 || n_cpu > MAX_LEVELS) { fclose(f); return -2; }
            for (int i = 0; i < n_cpu; i++) if (fscanf(f, "%d", &cpu_lv[i]) != 1) { fclose(f); return -2; }
        } else if (!strcmp(tok, "gpu_levels")) {
            if (fscanf(f, "%d", &n_gpu) != 1) break;
            if (n_gpu <= 0 || n_gpu > MAX_LEVELS) { fclose(f); return -2; }
            for (int i = 0; i < n_gpu; i++) if (fscanf(f, "%d", &gpu_lv[i]) != 1) { fclose(f); return -2; }
        } else if (!strcmp(tok, "feature_names")) {
            for (int i = 0; i < FEAT_DIM; i++) if (fscanf(f, "%127s", tok) != 1) break;
        } else if (!strcmp(tok, "lr")) { fscanf(f, "%f", &cfg->lr); }
        else if (!strcmp(tok, "gamma")) { fscanf(f, "%f", &cfg->gamma); }
        else if (!strcmp(tok, "eps")) { fscanf(f, "%f", &cfg->eps); }
        else if (!strcmp(tok, "batch")) { fscanf(f, "%d", &cfg->batch); }
        else if (!strcmp(tok, "target_sync")) { fscanf(f, "%d", &cfg->target_sync); }
        else if (!strcmp(tok, "temp_soft")) { fscanf(f, "%f", &cfg->temp_soft); }
        else if (!strcmp(tok, "temp_hard")) { fscanf(f, "%f", &cfg->temp_hard); }
        else if (!strcmp(tok, "soft_cpu_pct")) { fscanf(f, "%d", &cfg->soft_cpu); }
        else if (!strcmp(tok, "soft_gpu_pct")) { fscanf(f, "%d", &cfg->soft_gpu); }
        else if (!strcmp(tok, "min_cpu_pct")) { fscanf(f, "%d", &cfg->min_cpu); }
        else if (!strcmp(tok, "min_gpu_pct")) { fscanf(f, "%d", &cfg->min_gpu); }
        else if (!strcmp(tok, "max_switch")) { fscanf(f, "%d", &cfg->max_switch); }
        else if (!strcmp(tok, "w_perf")) { fscanf(f, "%f", &cfg->w_perf); }
        else if (!strcmp(tok, "w_energy")) { fscanf(f, "%f", &cfg->w_energy); }
        else if (!strcmp(tok, "w_lat")) { fscanf(f, "%f", &cfg->w_lat); }
        else if (!strcmp(tok, "w_thermal")) { fscanf(f, "%f", &cfg->w_thermal); }
        else if (!strcmp(tok, "w_switch")) { fscanf(f, "%f", &cfg->w_switch); }
        else if (!strcmp(tok, "learn")) { fscanf(f, "%d", &cfg->learn); }
        else if (!strcmp(tok, "learn_every")) { fscanf(f, "%d", &cfg->learn_every); }
        else if (!strcmp(tok, "replay_size")) { fscanf(f, "%d", &cfg->replay_size); }
        else {
            /* 权重数组：可带 t/m/v 前缀 */
            const char *nm = tok;
            Net *dst = net;
            int which = 0; /* 0=w 1=m 2=v */
            if (nm[0] == 't') { dst = target; nm++; have_target = 1; }
            else if (nm[0] == 'm') { which = 1; nm++; }
            else if (nm[0] == 'v') { which = 2; nm++; }
            int pi = param_index(nm);
            if (pi < 0) { fclose(f); return -2; }
            if (!allocated) {
                if (d_in <= 0 || hidden <= 0 || n_actions <= 0 || hidden > MAX_HIDDEN ||
                    n_actions > MAX_ACTIONS || d_in != FEAT_DIM ||
                    n_cpu * n_gpu != n_actions) { fclose(f); return -2; }
                if (net_alloc(net, d_in, hidden, n_actions, dueling, 1) != 0) { fclose(f); return -3; }
                if (net_alloc(target, d_in, hidden, n_actions, dueling, 0) != 0) { net_free(net); fclose(f); return -3; }
                allocated = 1;
                if (live && n_cpu > 0 && n_gpu > 0 && load_live(live, net, target) == 0) {
                    have_target = 1;
                    break;
                }
                /* load_live can reject a snapshot after reading its moments. */
                for (int k = 0; k < NPARAM; ++k) {
                    memset(net->m[k], 0, net->n[k] * sizeof(float));
                    memset(net->v[k], 0, net->n[k] * sizeof(float));
                }
            }
            int cnt = 0;
            if (fscanf(f, "%d", &cnt) != 1) { fclose(f); return -2; }
            if (cnt != net->n[pi]) { fclose(f); return -2; }
            float *dstarr = which == 0 ? dst->w[pi] : (which == 1 ? net->m[pi] : net->v[pi]);
            for (int i = 0; i < cnt; i++) {
                float val;
                if (fscanf(f, "%f", &val) != 1) { fclose(f); return -2; }
                dstarr[i] = val;
            }
        }
    }
    fclose(f);
    if (!allocated) return -2;
    if (!have_target) net_copy(target, net);
    if (n_cpu > 0) { net->n_cpu = n_cpu; memcpy(net->cpu_levels, cpu_lv, sizeof(int) * n_cpu); }
    if (n_gpu > 0) { net->n_gpu = n_gpu; memcpy(net->gpu_levels, gpu_lv, sizeof(int) * n_gpu); }
    if (target->n_cpu == 0) { target->n_cpu = net->n_cpu; memcpy(target->cpu_levels, net->cpu_levels, sizeof net->cpu_levels); }
    if (target->n_gpu == 0) { target->n_gpu = net->n_gpu; memcpy(target->gpu_levels, net->gpu_levels, sizeof net->gpu_levels); }
    if (net->n_cpu <= 0 || net->n_gpu <= 0) return -2;
    return 0;
}

/* Windows 的 rename 无法覆盖已有文件，主机多轮测试也需要原子替换。 */
static int replace_file(const char *tmp, const char *path) {
#ifdef _WIN32
    return MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(tmp, path);
#endif
}

/* 在线权重（二进制）：header + w/t/m/v */
static int save_live(const char *path, const Net *net, const Net *target) {
    char tmp[700];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return -1;
    int hdr[6] = { LIVE_MAGIC, net->d_in, net->hidden, net->n_actions, net->dueling, net->adam_t };
    if (fwrite(hdr, sizeof(int), 6, f) != 6) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fwrite(net->w[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fwrite(target->w[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fwrite(net->m[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fwrite(net->v[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    if (fclose(f)) return -1;
    return replace_file(tmp, path);
}

static int load_live(const char *path, Net *net, Net *target) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int hdr[6];
    if (fread(hdr, sizeof(int), 6, f) != 6 || hdr[0] != LIVE_MAGIC) { fclose(f); return -1; }
    if (hdr[1] != net->d_in || hdr[2] != net->hidden || hdr[3] != net->n_actions || hdr[4] != net->dueling) { fclose(f); return -1; }
    long bytes = sizeof hdr;
    for (int k = 0; k < NPARAM; k++) bytes += 4 * net->n[k] * sizeof(float);
    if (fseek(f, 0, SEEK_END) || ftell(f) != bytes || fseek(f, sizeof hdr, SEEK_SET)) {
        fclose(f);
        return -1;
    }
    for (int k = 0; k < NPARAM; k++) if (fread(net->w[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fread(target->w[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fread(net->m[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) if (fread(net->v[k], sizeof(float), (size_t)net->n[k], f) != (size_t)net->n[k]) { fclose(f); return -1; }
    if (hdr[5] < 0 || hdr[5] > 1000000000) { fclose(f); return -1; }
    for (int k = 0; k < NPARAM; k++) for (int i = 0; i < net->n[k]; ++i)
        if (!(fabsf(net->w[k][i]) <= 100 && fabsf(target->w[k][i]) <= 100 &&
              fabsf(net->m[k][i]) <= 100 && net->v[k][i] >= 0 && net->v[k][i] <= 10000)) {
            fclose(f); return -1;
        }
    net->adam_t = hdr[5];
    fclose(f);
    return 0;
}

/* ---------------- 前向 / 反传 / 优化 ---------------- */

/* 权重按行连续存储。按输入行累加，保持每个输出的求和顺序，跳过为零的输入。 */
static void forward_hidden(const Net *net, const float *x, float *h, float *q) {
    int H = net->hidden, A = net->n_actions;
    const float *W1 = net->w[0], *Wv = net->w[2], *Wa = net->w[4];
    memcpy(h, net->w[1], H * sizeof(float));
    for (int i = 0; i < net->d_in; i++) {
        if (x[i] == 0.0f) continue;
        const float *row = W1 + i * H;
        for (int j = 0; j < H; j++) h[j] += x[i] * row[j];
    }
    memcpy(q, net->w[5], A * sizeof(float));
    float v = net->w[3][0];
    for (int j = 0; j < H; j++) {
        if (h[j] <= 0.0f) { h[j] = 0.0f; continue; }
        if (net->dueling) v += h[j] * Wv[j];
        const float *row = Wa + j * A;
        for (int a = 0; a < A; a++) q[a] += h[j] * row[a];
    }
    if (net->dueling) {
        float mean = 0.0f;
        for (int a = 0; a < A; a++) mean += q[a];
        mean /= (float)A;
        for (int a = 0; a < A; a++) q[a] = v + q[a] - mean;
    }
}

static void net_forward(const Net *net, const float *x, float *q) {
    float h[MAX_HIDDEN];
    forward_hidden(net, x, h, q);
}

static void backprop_sample(const Net *net, const float *x, int a, float y, int B, float **g) {
    int H = net->hidden, A = net->n_actions;
    float h[MAX_HIDDEN], q[MAX_ACTIONS], da[MAX_ACTIONS], dz[MAX_HIDDEN] = {0};
    const float *Wv = net->w[2], *Wa = net->w[4];
    forward_hidden(net, x, h, q);
    float gq = fmaxf(-1.f, fminf(1.f, q[a] - y)) / (float)B; /* Huber */
    if (net->dueling) {
        g[3][0] += gq;
        /* 每个动作的梯度只算一次。ReLU 未激活时对应的整行梯度为零。 */
        for (int k = 0; k < A; k++) {
            da[k] = (k == a ? gq : 0.0f) - gq / (float)A;
            g[5][k] += da[k];
        }
        for (int j = 0; j < H; j++) {
            if (h[j] == 0.0f) continue;
            g[2][j] += h[j] * gq;
            float s = gq * Wv[j];
            for (int k = 0; k < A; k++) {
                g[4][j * A + k] += h[j] * da[k];
                s += da[k] * Wa[j * A + k];
            }
            dz[j] = s;
        }
    } else {
        g[5][a] += gq;
        for (int j = 0; j < H; j++) {
            if (h[j] == 0.0f) continue;
            g[4][j * A + a] += h[j] * gq;
            dz[j] = gq * Wa[j * A + a];
        }
    }
    for (int j = 0; j < H; j++) g[1][j] += dz[j];
    for (int i = 0; i < net->d_in; i++) {
        if (x[i] == 0.0f) continue;
        for (int j = 0; j < H; j++) g[0][i * H + j] += x[i] * dz[j];
    }
}

static void net_adam(Net *net, const Cfg *cfg, float **g) {
    net->adam_t++;
    int t = net->adam_t;
    float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(b1, (float)t), bc2 = 1.0f - powf(b2, (float)t);
    for (int k = 0; k < NPARAM; k++) {
        for (int i = 0; i < net->n[k]; i++) {
            float gg = g[k][i];
            net->m[k][i] = b1 * net->m[k][i] + (1.0f - b1) * gg;
            net->v[k][i] = b2 * net->v[k][i] + (1.0f - b2) * gg * gg;
            float mh = net->m[k][i] / bc1;
            float vh = net->v[k][i] / bc2;
            net->w[k][i] -= cfg->lr * mh / (sqrtf(vh) + eps);
        }
    }
}

/* ---------------- 动作与安全层 ---------------- */

static void decode_action(const Net *net, int idx, int *cpu, int *gpu) {
    int ng = net->n_gpu;
    int total = net->n_cpu * ng;
    idx = ((idx % total) + total) % total;
    *cpu = net->cpu_levels[idx / ng];
    *gpu = net->gpu_levels[idx % ng];
}

static int nearest_level(const int *levels, int n, int v) {
    int best = levels[0], bd = abs(levels[0] - v);
    for (int i = 1; i < n; i++) {
        int d = abs(levels[i] - v);
        if (d < bd) { bd = d; best = levels[i]; }
    }
    return best;
}

static int encode_action(const Net *net, int cpu, int gpu) {
    int ci = 0, gi = 0;
    for (int i = 1; i < net->n_cpu; i++)
        if (abs(net->cpu_levels[i] - cpu) < abs(net->cpu_levels[ci] - cpu)) ci = i;
    for (int i = 1; i < net->n_gpu; i++)
        if (abs(net->gpu_levels[i] - gpu) < abs(net->gpu_levels[gi] - gpu)) gi = i;
    return ci * net->n_gpu + gi;
}

static int temperature_setting(const char *value, int lo, int fallback) {
    if (!value || value[0] == '0') return fallback;
    size_t length = strlen(value);
    if ((length != 2 && length != 3) || strspn(value, "0123456789") != length) return fallback;
    int temp = atoi(value);
    return temp >= lo && temp <= 120 ? temp : fallback;
}

/* Fixed modes use the requested walls. In AI mode the policy shield still
 * takes precedence if it would reduce frequency earlier. */
static void thermal_config(Cfg *cfg, State *st, int use_policy) {
    int soft = temperature_setting(getenv("FREQFORGE_SOFT_C"), 40, 80);
    int hard = temperature_setting(getenv("FREQFORGE_HARD_C"), 41, 92);
    if (soft < hard || (soft == 120 && hard == 120)) {
        cfg->temp_soft = use_policy ? fminf(cfg->temp_soft, soft) : soft;
        cfg->temp_hard = use_policy ? fminf(cfg->temp_hard, hard) : hard;
    }
    cfg->battery_limit_decic = temperature_setting(getenv("FREQFORGE_BATTERY_C"), 30, 42) * 10;
    cfg->assist_limit = temperature_setting(getenv("FREQFORGE_ASSIST_C"), 35, 75);
    if (cfg->assist_limit > cfg->temp_soft) cfg->assist_limit = (int)cfg->temp_soft;
    const char *counters = getenv("FREQFORGE_THERMAL_STATE");
    if (counters && strlen(counters) == 3 && counters[1] == ':' &&
        counters[0] >= '0' && counters[0] <= '2' && counters[2] >= '0' && counters[2] <= '9') {
        st->hot_streak = counters[0] - '0';
        st->cooldown = counters[2] - '0';
    }
}

static int thermal_hard(const Cfg *cfg, State *st, float temp) {
    if (temp >= cfg->temp_hard) st->hot_streak++; else st->hot_streak = 0;
    if (st->hot_streak >= 3) { st->cooldown = 10; st->hot_streak = 0; }
    if (st->cooldown > 0) {
        st->cooldown--;
        return 1;
    }
    return temp >= cfg->temp_hard;
}

static void shield_apply(const Cfg *cfg, State *st, float cpu_temp, float gpu_temp,
                         int action_idx, const Net *net, int *out_idx, int *out_cpu, int *out_gpu) {
    int cpu, gpu;
    decode_action(net, action_idx, &cpu, &gpu);
    float temp = fmaxf(cpu_temp, gpu_temp);
    int hard = thermal_hard(cfg, st, temp);
    if (hard) {
        if (cpu > cfg->min_cpu) cpu = cfg->min_cpu;
        if (gpu > cfg->min_gpu) gpu = cfg->min_gpu;
    } else if (temp >= cfg->temp_soft) {
        if (cpu > cfg->soft_cpu) cpu = cfg->soft_cpu;
        if (gpu > cfg->soft_gpu) gpu = cfg->soft_gpu;
    }
    if (cpu < cfg->min_cpu) cpu = cfg->min_cpu;
    if (gpu < cfg->min_gpu) gpu = cfg->min_gpu;
    if (hard) {
        if (cpu > cfg->min_cpu) cpu = cfg->min_cpu;
        if (gpu > cfg->min_gpu) gpu = cfg->min_gpu;
    } else {
        int lim = cfg->max_switch;
        if (cpu < st->prev_cpu - lim) cpu = st->prev_cpu - lim;
        if (cpu > st->prev_cpu + lim) cpu = st->prev_cpu + lim;
        if (gpu < st->prev_gpu - lim) gpu = st->prev_gpu - lim;
        if (gpu > st->prev_gpu + lim) gpu = st->prev_gpu + lim;
    }
    st->prev_cpu = cpu; st->prev_gpu = gpu;
    cpu = nearest_level(net->cpu_levels, net->n_cpu, cpu);
    gpu = nearest_level(net->gpu_levels, net->n_gpu, gpu);
    st->prev_cpu = cpu; st->prev_gpu = gpu;
    *out_cpu = cpu; *out_gpu = gpu;
    *out_idx = encode_action(net, cpu, gpu);
}

/* ---------------- 特征 ---------------- */

static float clip01(float v) { return v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v); }
static float clipm11(float v) { return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v); }

static void build_features(const State *st, const Obs *obs, float *x) {
    float cu = clip01(obs->cpu_util), gu = clip01(obs->gpu_util);
    float cc = clip01((float)obs->prev_cpu_pct / 100.0f);
    float gc = clip01((float)obs->prev_gpu_pct / 100.0f);
    float dc = cu * cc; if (dc > 2.0f) dc = 2.0f;
    float dg = gu * gc; if (dg > 2.0f) dg = 2.0f;
    float pdc = dc, pdg = dg;
    if (st->have_last) {
        pdc = clip01(st->p_util_c) * clip01((float)st->last_obs_prev_cpu / 100.0f);
        pdg = clip01(st->p_util_g) * clip01((float)st->last_obs_prev_gpu / 100.0f);
        if (pdc > 2.0f) pdc = 2.0f;
        if (pdg > 2.0f) pdg = 2.0f;
    }
    x[0] = cu;
    x[1] = gu;
    x[2] = dc;
    x[3] = dg;
    x[4] = dc - pdc;
    x[5] = dg - pdg;
    x[6] = clipm11(cc - dc);
    x[7] = clipm11(gc - dg);
    x[8] = cc;
    x[9] = gc;
    x[10] = obs->cpu_temp / 100.0f;
    x[11] = obs->gpu_temp / 100.0f;
    x[12] = clip01(obs->cpu_freq_ratio);
    x[13] = clip01(obs->gpu_freq_ratio);
    x[14] = clip01(obs->gpu_mem_ratio);
    x[15] = obs->cpu_power / 65.0f;
    x[16] = obs->gpu_power / 115.0f;
    x[17] = 1.0f;
}

/* ---------------- 遥测 ---------------- */

static int read_long_file(const char *path, long *out) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    long v;
    int ok = fscanf(f, "%ld", &v) == 1;
    fclose(f);
    if (!ok) return -1;
    *out = v;
    return 0;
}

/* A cool SoC sensor must not mask a hot CPU cluster or a second GPU zone. */
static void read_temperatures(const char *root, Obs *o) {
    DIR *d = opendir(root);
    struct dirent *e;
    float ct = -1, gt = -1;
    while (d && (e = readdir(d))) {
        if (strncmp(e->d_name, "thermal_zone", 12) != 0) continue;
        char node[300], type[128];
        snprintf(node, sizeof node, "/%s/type", e->d_name);
        if (!dc_scalar(root, node, type, sizeof type)) continue;
        for (char *c = type; *c; c++) if (*c >= 'A' && *c <= 'Z') *c += 'a' - 'A';
        int gpu = strstr(type, "gpu") != NULL;
        if (!gpu && !strstr(type, "cpu") && !strstr(type, "soc")) continue;
        if (strstr(type, "batt")) continue;
        snprintf(node, sizeof node, "/%s/temp", e->d_name);
        int v = dc_integer(root, node, 1, 200000);
        if (v < 1 || (v > 200 && v <= 1000)) continue;
        float t = v > 1000 ? v / 1000.f : (float)v;
        if (gpu) gt = fmaxf(gt, t);
        else ct = fmaxf(ct, t);
    }
    if (d) closedir(d);
    o->cpu_temp_valid = ct > 0;
    o->gpu_temp_valid = gt > 0;
    o->cpu_temp = o->cpu_temp_valid ? ct : 45.f;
    o->gpu_temp = o->gpu_temp_valid ? gt : o->cpu_temp;
}

/* The first eight fields exclude guest time already counted by user/nice. */
static int cpu_ticks(const char *row, double *total, double *idle, float *util) {
    double sum = 0, inactive = 0;
    *util = 0;
    for (int i = 0; i < 8; ++i) {
        row += strspn(row, " \t");
        if (!*row && i >= 4) break;
        char *end;
        errno = 0;
        unsigned long long ticks = strtoull(row, &end, 10);
        if (errno || *row < '0' || *row > '9' || (*end && *end != ' ' && *end != '\t')) {
            *total = *idle = 0;
            return 0;
        }
        sum += ticks;
        if (i == 3 || i == 4) inactive += ticks;
        row = end;
    }
    double dt = sum - *total, di = inactive - *idle;
    int valid = *total > 0 && dt > 0 && di >= 0 && di <= dt;
    *total = sum;
    *idle = inactive;
    *util = valid ? (float)(1 - di / dt) : 0;
    return valid;
}

static void read_cpu_usage(FILE *f, State *st, Obs *o) {
    char line[512];
    unsigned seen = 0;
    o->cpu_util = o->busiest_core = 0;
    if (!f || !dc_line(f, line, sizeof line) || strncmp(line, "cpu ", 4)) {
        st->stat_total = st->stat_idle = 0;
        f = NULL;
    }
    o->cpu_valid = f && cpu_ticks(line + 4, &st->stat_total, &st->stat_idle, &o->cpu_util);
    while (f && dc_line(f, line, sizeof line) && !strncmp(line, "cpu", 3)) {
        char *end;
        long i = strtol(line + 3, &end, 10);
        if (end == line + 3 || *end != ' ' || i < 0 || i >= MAX_CORES) continue;
        float util;
        if (cpu_ticks(end, &st->core_total[i], &st->core_idle[i], &util))
            o->busiest_core = fmaxf(o->busiest_core, util);
        seen |= 1u << i;
    }
    for (int i = 0; i < MAX_CORES; ++i)
        if (!(seen & (1u << i))) st->core_total[i] = st->core_idle[i] = 0;
}

static float read_cpu_freq_ratio(void) {
    DIR *d = opendir("/sys/devices/system/cpu/cpufreq");
    if (!d) return 0.5f;
    struct dirent *e;
    long best_hw = 0, best_cur = 0;
    while ((e = readdir(d))) {
        if (strncmp(e->d_name, "policy", 6) != 0) continue;
        char p[300];
        long hw = 0, cur = 0;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpufreq/%s/cpuinfo_max_freq", e->d_name);
        if (read_long_file(p, &hw) != 0) {
            snprintf(p, sizeof p, "/sys/devices/system/cpu/cpufreq/%s/scaling_max_freq", e->d_name);
            if (read_long_file(p, &hw) != 0) continue;
        }
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpufreq/%s/scaling_cur_freq", e->d_name);
        if (read_long_file(p, &cur) != 0) continue;
        if (hw > best_hw) { best_hw = hw; best_cur = cur; }
    }
    closedir(d);
    if (best_hw <= 0) return 0.5f;
    return clip01((float)best_cur / (float)best_hw);
}

static float read_gpu_util(void) {
    long v;
    if (read_long_file("/sys/class/kgsl/kgsl-3d0/gpu_busy_percentage", &v) == 0 && v >= 0 && v <= 100)
        return clip01((float)v / 100.0f);
    FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/gpubusy", "r");
    if (f) {
        long busy = 0, total = 0;
        int ok = fscanf(f, "%ld %ld", &busy, &total) == 2;
        fclose(f);
        if (ok && total > 0 && busy >= 0 && busy <= total) return clip01((float)busy / (float)total);
    }
    /* Some Mali kernels expose a percentage in the GPU devfreq load node. */
    DIR *dir = opendir("/sys/class/devfreq");
    if (dir) {
        struct dirent *e;
        while ((e = readdir(dir))) {
            if (!strstr(e->d_name, "gpu") && !strstr(e->d_name, "mali")) continue;
            char path[320], line[80], *end;
            snprintf(path, sizeof path, "/sys/class/devfreq/%s/load", e->d_name);
            if (!dc_scalar("", path, line, sizeof line)) continue;
            long pct = strtol(line, &end, 10);
            if (end != line && pct >= 0 && pct <= 100 && (*end == '%' || !*end)) {
                closedir(dir);
                return pct / 100.f;
            }
        }
        closedir(dir);
    }
    return -1.0f;
}

static float read_gpu_freq_ratio(void) {
    long clk = 0;
    if (read_long_file("/sys/class/kgsl/kgsl-3d0/gpuclk", &clk) != 0) return 0.5f;
    long maxf = 0;
    FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/gpu_available_frequencies", "r");
    if (f) {
        long v;
        while (fscanf(f, "%ld", &v) == 1) if (v > maxf) maxf = v;
        fclose(f);
    }
    if (maxf <= 0) {
        long mhz = 0;
        if (read_long_file("/sys/class/kgsl/kgsl-3d0/max_clock_mhz", &mhz) == 0 && mhz > 0) maxf = mhz * 1000000L;
    }
    if (maxf <= 0) return 0.5f;
    return clip01((float)clk / (float)maxf);
}

static float est_power_cpu(float cap, float util) {
    return 3.0f + 42.0f * powf(cap, 2.5f) * (0.25f + 0.75f * util);
}
static float est_power_gpu(float cap, float util) {
    return 5.0f + 90.0f * powf(cap, 2.5f) * (0.25f + 0.75f * util);
}

static void sample_obs(State *st, Obs *o) {
#ifdef FREQMIND_TEST_OBS
    /* Compiled only into the host integration-test executable. */
    const char *fixture = getenv("FM_TEST_OBS");
    if (fixture) {
        int cpu, gpu, temp;
        if (sscanf(fixture, "%d,%d,%d", &cpu, &gpu, &temp) != 3) exit(4);
        memset(o, 0, sizeof *o);
        o->cpu_valid = cpu >= 0 && cpu <= 100;
        o->gpu_valid = gpu >= 0 && gpu <= 100;
        o->cpu_temp_valid = o->gpu_temp_valid = temp >= 0 && temp <= 200;
        o->cpu_util = o->cpu_valid ? cpu * .01f : 0;
        o->gpu_util = o->gpu_valid ? gpu * .01f : 0;
        o->cpu_temp = o->gpu_temp = o->cpu_temp_valid ? temp : 45;
        const char *root = getenv("FM_TEST_SENSORS");
        if (root) {
            FILE *stat = dc_open(root, "/stat");
            read_cpu_usage(stat, st, o);
            if (stat) fclose(stat);
            read_temperatures(root, o);
        }
        o->prev_cpu_pct = st->prev_cpu; o->prev_gpu_pct = st->prev_gpu;
        o->cpu_freq_ratio = st->prev_cpu * .01f; o->gpu_freq_ratio = st->prev_gpu * .01f;
        o->cpu_power = est_power_cpu(o->cpu_freq_ratio, o->cpu_util);
        o->gpu_power = est_power_gpu(o->gpu_freq_ratio, o->gpu_util);
        return;
    }
#endif
    FILE *f = fopen("/proc/stat", "r");
    read_cpu_usage(f, st, o);
    if (f) fclose(f);
    read_temperatures("/sys/class/thermal", o);
    o->cpu_freq_ratio = read_cpu_freq_ratio();
    o->gpu_freq_ratio = read_gpu_freq_ratio();
    o->gpu_util = read_gpu_util();
    o->gpu_valid = o->gpu_util >= 0;
    if (!o->gpu_valid) o->gpu_util = 0;
    o->gpu_mem_ratio = 0.0f;
    o->prev_cpu_pct = st->prev_cpu;
    o->prev_gpu_pct = st->prev_gpu;
    float cap_c = (float)st->prev_cpu / 100.0f, cap_g = (float)st->prev_gpu / 100.0f;
    o->cpu_power = est_power_cpu(cap_c, o->cpu_util);
    o->gpu_power = est_power_gpu(cap_g, o->gpu_util);
}

/* ---------------- 状态持久化 ---------------- */

static void state_defaults(State *st) {
    memset(st, 0, sizeof *st);
    st->prev_cpu = 100; st->prev_gpu = 100;
    st->scene = -1;
    strcpy(st->train_reason, "session");
}

static int state_save(const char *path, const State *st) {
    char tmp[700];
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "w");
    if (!f) return -1;
    fprintf(f, "steps %d\nhot_streak %d\ncooldown %d\nprev_cpu %d\nprev_gpu %d\n",
            st->steps, st->hot_streak, st->cooldown, st->prev_cpu, st->prev_gpu);
    fprintf(f, "last_action %d\nlast_act_cpu %d\nlast_act_gpu %d\n", st->last_action, st->last_act_cpu, st->last_act_gpu);
    fprintf(f, "last_obs_prev_cpu %d\nlast_obs_prev_gpu %d\nhave_last %d\n",
            st->last_obs_prev_cpu, st->last_obs_prev_gpu, st->have_last);
    fprintf(f, "p_util_c %.7g\np_util_g %.7g\nstat_total %.17g\nstat_idle %.17g\n",
            st->p_util_c, st->p_util_g, st->stat_total, st->stat_idle);
    fprintf(f, "last_x");
    for (int i = 0; i < FEAT_DIM; i++) fprintf(f, " %.7g", st->last_x[i]);
    fprintf(f, "\ntrain_samples %d\n", st->train_samples);
    fprintf(f, "app %llu\nprofile_samples %d\nextra_delay %d\ndeferred %d\n",
            st->app, st->profile_samples, st->extra_delay, st->deferred);
    fprintf(f, "invalid_samples %d\n", st->invalid_samples);
    fprintf(f, "scene %d\n", st->scene);
    fprintf(f, "explorations %d\n", st->explorations);
    fprintf(f, "rollbacks %d\n", st->rollbacks);
    fprintf(f, "policy_diff %d\n", st->policy_diff);
    fprintf(f, "policy_checks %d\n", st->policy_checks);
    fprintf(f, "active_lr %.9g\n", st->active_lr);
    fprintf(f, "active_eps %.9g\n", st->active_eps);
    fprintf(f, "td_mae %.9g\n", st->td_mae);
    fprintf(f, "reward_ema %.9g\n", st->reward_ema);
    fprintf(f, "weight_drift %.9g\n", st->weight_drift);
    fprintf(f, "train_reason %s\n", st->train_reason);
    for (int i = 0; i < MAX_CORES; ++i)
        if (st->core_total[i] > 0)
            fprintf(f, "core %d %.17g %.17g\n", i, st->core_total[i], st->core_idle[i]);
    if (fclose(f)) return -1;
    return replace_file(tmp, path);
}

static int state_load(const char *path, State *st) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char key[64];
    while (fscanf(f, "%63s", key) == 1) {
        if (!strcmp(key, "steps")) fscanf(f, "%d", &st->steps);
        else if (!strcmp(key, "hot_streak")) fscanf(f, "%d", &st->hot_streak);
        else if (!strcmp(key, "cooldown")) fscanf(f, "%d", &st->cooldown);
        else if (!strcmp(key, "prev_cpu")) fscanf(f, "%d", &st->prev_cpu);
        else if (!strcmp(key, "prev_gpu")) fscanf(f, "%d", &st->prev_gpu);
        else if (!strcmp(key, "last_action")) fscanf(f, "%d", &st->last_action);
        else if (!strcmp(key, "last_act_cpu")) fscanf(f, "%d", &st->last_act_cpu);
        else if (!strcmp(key, "last_act_gpu")) fscanf(f, "%d", &st->last_act_gpu);
        else if (!strcmp(key, "last_obs_prev_cpu")) fscanf(f, "%d", &st->last_obs_prev_cpu);
        else if (!strcmp(key, "last_obs_prev_gpu")) fscanf(f, "%d", &st->last_obs_prev_gpu);
        else if (!strcmp(key, "have_last")) fscanf(f, "%d", &st->have_last);
        else if (!strcmp(key, "train_samples")) fscanf(f, "%d", &st->train_samples);
        else if (!strcmp(key, "app")) fscanf(f, "%llu", &st->app);
        else if (!strcmp(key, "profile_samples")) fscanf(f, "%d", &st->profile_samples);
        else if (!strcmp(key, "extra_delay")) fscanf(f, "%d", &st->extra_delay);
        else if (!strcmp(key, "deferred")) fscanf(f, "%d", &st->deferred);
        else if (!strcmp(key, "p_util_c")) fscanf(f, "%f", &st->p_util_c);
        else if (!strcmp(key, "p_util_g")) fscanf(f, "%f", &st->p_util_g);
        else if (!strcmp(key, "stat_total")) fscanf(f, "%lf", &st->stat_total);
        else if (!strcmp(key, "stat_idle")) fscanf(f, "%lf", &st->stat_idle);
        else if (!strcmp(key, "invalid_samples")) fscanf(f, "%d", &st->invalid_samples);
        else if (!strcmp(key, "scene")) fscanf(f, "%d", &st->scene);
        else if (!strcmp(key, "explorations")) fscanf(f, "%d", &st->explorations);
        else if (!strcmp(key, "rollbacks")) fscanf(f, "%d", &st->rollbacks);
        else if (!strcmp(key, "policy_diff")) fscanf(f, "%d", &st->policy_diff);
        else if (!strcmp(key, "policy_checks")) fscanf(f, "%d", &st->policy_checks);
        else if (!strcmp(key, "active_lr")) fscanf(f, "%f", &st->active_lr);
        else if (!strcmp(key, "active_eps")) fscanf(f, "%f", &st->active_eps);
        else if (!strcmp(key, "td_mae")) fscanf(f, "%f", &st->td_mae);
        else if (!strcmp(key, "reward_ema")) fscanf(f, "%f", &st->reward_ema);
        else if (!strcmp(key, "weight_drift")) fscanf(f, "%f", &st->weight_drift);
        else if (!strcmp(key, "train_reason")) fscanf(f, "%23s", st->train_reason);
        else if (!strcmp(key, "core")) {
            int i;
            double total, idle;
            if (fscanf(f, "%d %lf %lf", &i, &total, &idle) != 3) break;
            if (i >= 0 && i < MAX_CORES && idle >= 0 && idle <= total && isfinite(total)) {
                st->core_total[i] = total;
                st->core_idle[i] = idle;
            }
        } else if (!strcmp(key, "last_x")) {
            for (int i = 0; i < FEAT_DIM; i++) fscanf(f, "%f", &st->last_x[i]);
        } else break;
    }
    fclose(f);
    return 0;
}

/* ---------------- replay ---------------- */

static void replay_init(Replay *rep, int capacity) {
    rep->head = rep->count = 0;
    if (capacity < 1) capacity = 1;
    if (capacity > MAX_REPLAY) capacity = MAX_REPLAY;
    rep->capacity = capacity;
}

static void replay_append(Replay *rep, const Trans *item) {
    if (rep->count < rep->capacity) {
        int pos = (rep->head + rep->count) % rep->capacity;
        rep->items[pos] = *item;
        rep->count++;
    } else {
        rep->items[rep->head] = *item;
        rep->head = (rep->head + 1) % rep->capacity;
    }
}

static const Trans *replay_at(const Replay *rep, int index) {
    if (index < 0 || index >= rep->count) return NULL;
    return &rep->items[(rep->head + index) % rep->capacity];
}

#include <stddef.h>
#include "experience.h"

/* ---------------- 奖励（与 runtime.py RewardTracker 一致） ---------------- */

static float reward_of(const Cfg *cfg, const State *st, const Obs *now) {
    float cu = clip01(now->cpu_util), gu = clip01(now->gpu_util);
    /* Smooth the saturation penalty so small sensor noise near 97% cannot
     * flip the entire performance term. This remains a proxy for latency. */
    float sat_c = cu >= .98f ? 1.f : clip01((cu - .90f) / .08f);
    float sat_g = gu >= .98f ? 1.f : clip01((gu - .90f) / .08f);
    float perf = 1.0f - 0.5f * (sat_c + sat_g);
    float energy = 0.5f * (now->cpu_power / 65.0f + now->gpu_power / 115.0f);
    float temp = now->cpu_temp > now->gpu_temp ? now->cpu_temp : now->gpu_temp;
    float thermal = (temp - cfg->temp_soft) > 0.0f ? (temp - cfg->temp_soft) / 20.0f : 0.0f;
    float sw = (float)(abs(st->last_act_cpu - st->last_obs_prev_cpu) + abs(st->last_act_gpu - st->last_obs_prev_gpu)) / 200.0f;
    return cfg->w_perf * perf - cfg->w_energy * energy - cfg->w_lat * 0.5f * (sat_c + sat_g)
           - cfg->w_thermal * thermal - cfg->w_switch * sw;
}

/* ---------------- 学习一步 ---------------- */

static void learn_once(Net *net, Net *target, Cfg *cfg, const Replay *rep) {
    int B = cfg->batch;
    if (B > rep->count) B = rep->count;
    if (B <= 0) return;
    float scratch[MAX_HIDDEN * (FEAT_DIM + 2 + MAX_ACTIONS) + 1 + MAX_ACTIONS];
    float *g[NPARAM];
    size_t used = 0;
    for (int k = 0; k < NPARAM; k++) {
        g[k] = scratch + used;
        used += net->n[k];
    }
    memset(scratch, 0, used * sizeof(float));
    for (int b = 0; b < B; b++) {
        const Trans *t = replay_at(rep, rep->count == B ? b : rand() % rep->count);
        float y = td_target(net, target, cfg, t);
        backprop_sample(net, t->x, t->a, y, B, g);
    }
    net_adam(net, cfg, g);
}

/* ---------------- 主流程 ---------------- */

static int load_everything(const Paths *p, Net *net, Net *target, Cfg *cfg) {
    cfg_defaults(cfg);
    int rc = parse_policy(p->ai_policy, p->live, net, target, cfg);
    if (rc != 0) return rc;
    if (cfg->learn_every < MIN_LEARN_EVERY) cfg->learn_every = MIN_LEARN_EVERY;
    if (cfg->replay_size < 1) cfg->replay_size = 1;
    if (cfg->replay_size > MAX_REPLAY) cfg->replay_size = MAX_REPLAY;
    if (cfg->batch < 1) cfg->batch = 1;
    if (cfg->batch > cfg->replay_size) cfg->batch = cfg->replay_size;
    return 0;
}

/* 仅在新样本入池后调用。暂停期间的决策不计入更新或目标网同步周期。 */
static int learn_if_due(Net *net, Net *target, Cfg *cfg, State *st, const Replay *rep) {
    st->train_samples++;
    if (rep->count < cfg->batch || st->train_samples % cfg->learn_every != 0) return 0;
    learn_once(net, target, cfg, rep);
    if (cfg->target_sync > 0 && st->train_samples % cfg->target_sync < cfg->learn_every)
        net_copy(target, net);
    return 1;
}

static int greedy_action(const Net *net, const float *x) {
    float q[MAX_ACTIONS];
    net_forward(net, x, q);
    int best = 0;
    for (int a = 1; a < net->n_actions; a++) if (q[a] > q[best]) best = a;
    return best;
}

static int choose_action(const Net *net, const Cfg *cfg, const float *x) {
    int best = greedy_action(net, x);
    if (cfg->eps > 0 && (float)rand() / (float)RAND_MAX < cfg->eps) {
        int n = 0, adj[4], ng = net->n_gpu;
        if (best >= ng) adj[n++] = best - ng;
        if (best + ng < net->n_actions) adj[n++] = best + ng;
        if (best % ng) adj[n++] = best - 1;
        if (best % ng + 1 < ng) adj[n++] = best + 1;
        if (n) return adj[rand() % n];
    }
    return best;
}

static void synthetic_obs(State *st, Obs *o, int i) {
    float t = (float)i;
    o->cpu_util = clip01(0.35f + 0.30f * sinf(t * 0.07f));
    o->gpu_util = clip01(0.30f + 0.30f * sinf(t * 0.05f + 1.0f));
    o->cpu_temp = 55.0f + 20.0f * (0.5f + 0.5f * sinf(t * 0.02f));
    o->gpu_temp = o->cpu_temp - 3.0f;
    o->cpu_freq_ratio = (float)st->prev_cpu / 100.0f;
    o->gpu_freq_ratio = (float)st->prev_gpu / 100.0f;
    o->gpu_mem_ratio = 0.2f;
    o->prev_cpu_pct = st->prev_cpu;
    o->prev_gpu_pct = st->prev_gpu;
    o->cpu_power = est_power_cpu((float)st->prev_cpu / 100.0f, o->cpu_util);
    o->gpu_power = est_power_gpu((float)st->prev_gpu / 100.0f, o->gpu_util);
}

static int run_selftest(const Paths *p, int n) {
    mkdir_p(p->root);
    mkdir_p(p->state_dir);
    Paths sp = *p;
    snprintf(sp.state_dir, sizeof sp.state_dir, "%s/selftest", p->state_dir);
    snprintf(sp.live, sizeof sp.live, "%s/live.bin", sp.state_dir);
    snprintf(sp.replay, sizeof sp.replay, "%s/replay.bin", sp.state_dir);
    snprintf(sp.statef, sizeof sp.statef, "%s/state.txt", sp.state_dir);
    mkdir_p(sp.state_dir);
    remove(sp.live); remove(sp.replay); remove(sp.statef);

    Net net, target;
    Cfg cfg;
    int rc = load_everything(&sp, &net, &target, &cfg);
    if (rc != 0) { fprintf(stderr, "selftest: policy load failed rc=%d\n", rc); return 2; }
    State st; state_defaults(&st);
    Replay rep;
    replay_init(&rep, cfg.replay_size);
    srand(12345);
    int min_c = 100, max_c = 0, min_g = 100, max_g = 0, hot_steps = 0, learn_steps = 0;
    int bad = 0;
    int min_cpu_lvl = nearest_level(net.cpu_levels, net.n_cpu, cfg.min_cpu);
    int min_gpu_lvl = nearest_level(net.gpu_levels, net.n_gpu, cfg.min_gpu);
    float last_temp = 0.0f;
    for (int i = 0; i < n; i++) {
        Obs obs;
        synthetic_obs(&st, &obs, i);
        if (i >= n - 20) obs.cpu_temp = 93.0f; /* 末段强制过热，验证安全层 */
        last_temp = obs.cpu_temp;
        float x[FEAT_DIM];
        build_features(&st, &obs, x);
        if (st.have_last) {
            float r = reward_of(&cfg, &st, &obs);
            Trans item;
            memcpy(item.x, st.last_x, sizeof x);
            memcpy(item.x2, x, sizeof x);
            item.a = st.last_action; item.r = r; item.done = 0;
            replay_append(&rep, &item);
        }
        int idx = choose_action(&net, &cfg, x);
        int oidx, oc, og;
        int cap_before_c = st.prev_cpu, cap_before_g = st.prev_gpu;
        shield_apply(&cfg, &st, obs.cpu_temp, obs.gpu_temp, idx, &net, &oidx, &oc, &og);
        memcpy(st.last_x, x, sizeof x);
        st.last_action = oidx; st.last_act_cpu = oc; st.last_act_gpu = og;
        st.last_obs_prev_cpu = cap_before_c; st.last_obs_prev_gpu = cap_before_g;
        st.p_util_c = obs.cpu_util; st.p_util_g = obs.gpu_util;
        st.have_last = 1;
        st.prev_cpu = oc; st.prev_gpu = og;
        st.steps++;
        if (oc < min_c) min_c = oc; if (oc > max_c) max_c = oc;
        if (og < min_g) min_g = og; if (og > max_g) max_g = og;
        if (i > 0 && cfg.learn) learn_steps += learn_if_due(&net, &target, &cfg, &st, &rep);
        if (obs.cpu_temp >= cfg.temp_hard || obs.gpu_temp >= cfg.temp_hard) {
            hot_steps++;
            if (oc != min_cpu_lvl || og != min_gpu_lvl) bad = 1;
        }
    }
    printf("selftest steps=%d actions_cpu=[%d,%d] actions_gpu=[%d,%d] hot_steps=%d learn_steps=%d last_temp=%.1f\n",
           n, min_c, max_c, min_g, max_g, hot_steps, learn_steps, last_temp);
    if (max_c > 100 || min_c < min_cpu_lvl || max_g > 100 || min_g < min_gpu_lvl) bad = 1;
    printf("selftest %s\n", bad ? "FAIL" : "OK");
    net_free(&net); net_free(&target);
    return bad ? 1 : 0;
}

#include "adaptive.h"

#include "online.h"

/* The 45°C fallback is a model input only. A missing sensor cannot trip a low wall. */
static float measured_peak(const Obs *o) {
    return fmaxf(o->cpu_temp_valid ? o->cpu_temp : -1, o->gpu_temp_valid ? o->gpu_temp : -1);
}

static const char *thermal_level(const Cfg *cfg, const State *st, float temp, int battery) {
    if (temp >= cfg->temp_hard || st->cooldown > 0) return "hard";
    if (battery >= cfg->battery_limit_decic) return "battery";
    if (temp >= cfg->temp_soft) return "soft";
    return temp < 0 ? "unknown" : "normal";
}

static int cmd_thermal(void) {
    Cfg cfg; cfg_defaults(&cfg);
    State st; state_defaults(&st);
    thermal_config(&cfg, &st, 0);
    Obs obs = {0};
    const char *root = "/sys/class/thermal";
    int battery = dc_battery_temp("");
#ifdef FREQMIND_TEST_OBS
    if (getenv("FM_TEST_SENSORS")) root = getenv("FM_TEST_SENSORS");
    if (getenv("FM_TEST_BATTERY")) battery = atoi(getenv("FM_TEST_BATTERY"));
#endif
    read_temperatures(root, &obs);
    float peak = measured_peak(&obs);
    const char *level = thermal_level(&cfg, &st, peak, battery);
    thermal_hard(&cfg, &st, peak);
    printf("%s:%d:%d\n", level, st.hot_streak, st.cooldown);
    return 0;
}

static int cmd_step(const Paths *p) {
    if (access(p->state_dir, F_OK) != 0) mkdir_p(p->state_dir);
    Net net, target;
    Cfg cfg;
    int rc = load_everything(p, &net, &target, &cfg);
    if (rc != 0) { fprintf(stderr, "freqmindd: load policy failed rc=%d\n", rc); return 2; }
    State st; state_defaults(&st);
    state_load(p->statef, &st);
    thermal_config(&cfg, &st, 1);
    int recovered = 0;
    if (!net.adam_t && !access(p->live, F_OK)) {
        if (!restore_checked(p, &net, &target, &st)) return 3;
        recovered = 1;
    }
    const char *package = getenv("FREQFORGE_APP");
    unsigned long long app = app_key(package);
    int switched = recovered || getenv("FREQFORGE_NEW_SESSION") != NULL || st.app != app;
    if (switched) st.have_last = 0;
    st.app = app;

    Obs obs;
    sample_obs(&st, &obs);
    DeviceContext ctx = device_context_read("");
#ifdef FREQMIND_TEST_OBS
    if (getenv("FM_TEST_OBS")) {
        ctx = (DeviceContext){80, 300, 0, 0, 0, 0};
        if (getenv("FM_TEST_BATTERY")) ctx.battery_temp_decic = atoi(getenv("FM_TEST_BATTERY"));
        if (getenv("FM_TEST_BUSY")) ctx.io_pressure = 25;
    }
#endif
    const char *level = thermal_level(&cfg, &st, measured_peak(&obs), ctx.battery_temp_decic);
    st.deferred = context_busy(&cfg, ctx);
    int valid = obs.cpu_valid && obs.gpu_valid && obs.cpu_temp_valid;
    st.scene = valid ? workload(obs.cpu_util * obs.prev_cpu_pct / 100.f,
                                obs.gpu_util * obs.prev_gpu_pct / 100.f) : -1;
    Profiles profiles = {0};
    Profile *aggregate = NULL, *profile = NULL;
    if (app && valid) {
        profiles_load(p->profiles, &profiles);
        aggregate = profile_find(&profiles, app, 0);
        if (aggregate) profile = &profiles.scenes[aggregate - profiles.slots][st.scene];
    }
    const char *training = getenv("FREQFORGE_TRAIN");
    const char *reason = NULL;
    if (!cfg.learn || (training && !strcmp(training, "0"))) reason = "off";
    else if (package && !app) reason = "app";
    else if (recovered) reason = "rollback";
    else if (st.deferred) reason = "context";
    else if (!valid) { reason = "telemetry"; st.invalid_samples++; }
    else if (training_too_hot(&st, &obs)) reason = "thermal";
    if (reason) st.have_last = 0;
    cfg.learn = !reason;
    strcpy(st.train_reason, reason ? reason : st.have_last ? "active" : "session");
    schedule_rates(&cfg, &st, profile, &obs, ctx);
    float x[FEAT_DIM];
    build_features(&st, &obs, x);

    Replay batch;
    int due = 0;
    if (cfg.learn && st.have_last && st.last_action >= 0 && st.last_action < net.n_actions) {
        Trans item = {.a = st.last_action, .r = reward_of(&cfg, &st, &obs)};
        memcpy(item.x, st.last_x, sizeof x);
        memcpy(item.x2, x, sizeof x);
        if (!usable(&item, net.n_actions)) {
            st.invalid_samples++;
            st.have_last = cfg.learn = 0;
            cfg.eps = st.active_eps = st.active_lr = 0;
            strcpy(st.train_reason, "telemetry");
            build_features(&st, &obs, x);
        } else {
            due = collect_batch(p, &net, &target, &cfg, &st, &item, &batch);
            if (due < 0) return 3;
            if (app) {
                aggregate = profile_find(&profiles, app, 1);
                profile = &profiles.scenes[aggregate - profiles.slots][st.scene];
                profile->key = app;
                profile_update(aggregate, &obs, st.steps);
                profile_update(profile, &obs, st.steps);
                if (profile_store(p->profiles, &profiles, aggregate) != 0) return 3;
            }
        }
    }
    int idx = choose_action(&net, &cfg, x);
    /* A missing utilization sample must not look like an idle device.
     * Hold the affected axis before applying the normal thermal shield. */
    if (!obs.cpu_valid || !obs.gpu_valid) {
        int c, g;
        decode_action(&net, idx, &c, &g);
        idx = encode_action(&net, obs.cpu_valid ? c : st.prev_cpu,
                            obs.gpu_valid ? g : st.prev_gpu);
    }
    if (cfg.eps && idx != greedy_action(&net, x)) st.explorations++;
    int oidx, oc, og;
    int cap_before_c = st.prev_cpu, cap_before_g = st.prev_gpu;
    st.profile_samples = profile ? profile->samples : 0;
    if (!obs.cpu_temp_valid) obs.cpu_temp = -1;
    if (!obs.gpu_temp_valid) obs.gpu_temp = -1;
    st.extra_delay = adaptive_action(&cfg, &st, &net, &obs, ctx, profile, switched,
                                     idx, &oidx, &oc, &og);

    memcpy(st.last_x, x, sizeof x);
    st.last_action = oidx; st.last_act_cpu = oc; st.last_act_gpu = og;
    st.last_obs_prev_cpu = cap_before_c; st.last_obs_prev_gpu = cap_before_g;
    st.p_util_c = obs.cpu_util; st.p_util_g = obs.gpu_util;
    st.have_last = cfg.learn;
    st.prev_cpu = oc; st.prev_gpu = og;
    st.steps++;

    if (due && !checked_update(p, &net, &target, &cfg, &st, &batch, x)) return 3;
    if (state_save(p->statef, &st) != 0) return 3;

    const char *hints = getenv("FREQFORGE_HINTS");
    printf("%d %d", oc, og);
    if (hints && !strcmp(hints, "1")) {
        printf(" %d", st.extra_delay);
        if (getenv("FREQFORGE_THERMAL_STATE"))
            printf(" %s:%d:%d", level, st.hot_streak, st.cooldown);
        const char *debug = getenv("FREQFORGE_DEBUG");
        if (debug && !strcmp(debug, "1")) {
            int raw_cpu, raw_gpu;
            decode_action(&net, idx, &raw_cpu, &raw_gpu);
            printf(" cpu_util_pct=%d gpu_util_pct=%d cpu_temp_decic=%d gpu_temp_decic=%d"
                   " battery_pct=%d battery_temp_decic=%d charging=%d"
                   " mem_pressure=%d io_pressure=%d cpu_pressure=%d"
                   " raw_cpu=%d raw_gpu=%d train=%d train_samples=%d adam_t=%d"
                   " profile_samples=%d context_deferred=%d hot_streak=%d cooldown=%d",
                   obs.cpu_valid ? (int)lroundf(obs.cpu_util * 100) : -1,
                   obs.gpu_valid ? (int)lroundf(obs.gpu_util * 100) : -1,
                   obs.cpu_temp_valid ? (int)lroundf(obs.cpu_temp * 10) : -1,
                   obs.gpu_temp_valid ? (int)lroundf(obs.gpu_temp * 10) : -1,
                   ctx.battery_pct, ctx.battery_temp_decic, ctx.charging,
                   ctx.mem_pressure, ctx.io_pressure, ctx.cpu_pressure,
                   raw_cpu, raw_gpu, !!cfg.learn, st.train_samples, net.adam_t,
                   st.profile_samples, st.deferred, st.hot_streak, st.cooldown);
            printf(" scene=%d invalid_samples=%d explorations=%d rollbacks=%d lr_nano=%d eps_ppm=%d"
                   " td_milli=%d reward_milli=%d prev_cpu_pct=%d prev_gpu_pct=%d"
                   " cpu_ratio_pct=%d gpu_ratio_pct=%d",
                   st.scene, st.invalid_samples, st.explorations, st.rollbacks,
                   (int)lroundf(st.active_lr * 1e9f), (int)lroundf(st.active_eps * 1e6f),
                   (int)lroundf(st.td_mae * 1000), (int)lroundf(st.reward_ema * 1000),
                   obs.prev_cpu_pct, obs.prev_gpu_pct,
                   (int)lroundf(obs.cpu_freq_ratio * 100), (int)lroundf(obs.gpu_freq_ratio * 100));
        }
    }
    putchar('\n');
    net_free(&net); net_free(&target);
    return 0;
}

static int cmd_status(const Paths *p) {
    Net net, target;
    Cfg cfg;
    int rc = load_everything(p, &net, &target, &cfg);
    if (rc != 0) { fprintf(stderr, "freqmindd: load policy failed rc=%d\n", rc); return 2; }
    State st; state_defaults(&st);
    state_load(p->statef, &st);
    int rn = online_status(p, &st, &cfg);
    puts("thermal_supported=1");
    printf("batch=%d\nreplay_capacity=%d\nlearn_every=%d\n", cfg.batch, cfg.replay_size, cfg.learn_every);
    printf("profile_samples=%d\nextra_delay=%d\ncontext_deferred=%d\n",
           st.profile_samples, st.extra_delay, st.deferred);
    printf("policy_ok=1\nsteps=%d\nprev_cpu=%d\nprev_gpu=%d\nhot_streak=%d\ncooldown=%d\nreplay=%d\nadam_t=%d\n",
           st.steps, st.prev_cpu, st.prev_gpu, st.hot_streak, st.cooldown, rn, net.adam_t);
    net_free(&net); net_free(&target);
    return 0;
}

/* 数值对齐用：读 18 个特征（命令行或 stdin），打印 30 个 Q 值。只用 shipped 权重。 */
static int cmd_q(const Paths *p, int n, char **vals) {
    Net net, target;
    Cfg cfg;
    cfg_defaults(&cfg);
    int rc = parse_policy(p->ai_policy, NULL, &net, &target, &cfg);
    if (rc != 0) { fprintf(stderr, "freqmindd: load policy failed rc=%d\n", rc); return 2; }
    float x[FEAT_DIM];
    for (int i = 0; i < FEAT_DIM; i++) {
        if (i < n) x[i] = (float)atof(vals[i]);
        else if (scanf("%f", &x[i]) != 1) x[i] = 0.0f;
    }
    float q[MAX_ACTIONS];
    net_forward(&net, x, q);
    for (int a = 0; a < net.n_actions; a++)
        printf("%.6f%s", q[a], a + 1 < net.n_actions ? " " : "\n");
    net_free(&net); net_free(&target);
    return 0;
}

static int cmd_reset(const Paths *p) {
    remove(p->live); remove(p->replay); remove(p->statef);
    remove(p->profiles); remove(p->stable);
    printf("OK\n");
    return 0;
}

static void usage(void) {
    fprintf(stderr, "freqmindd <step|status|thermal|reset|selftest [N]>  [FREQFORGE_MODDIR=...]\n");
}

int main(int argc, char **argv) {
    if (argc < 2) { usage(); return 1; }
    char root[512];
    const char *env = getenv("FREQFORGE_MODDIR");
    if (env && *env) {
        snprintf(root, sizeof root, "%s", env);
    } else {
        char buf[512];
        snprintf(buf, sizeof buf, "%s", argv[0]);
        char *s1 = NULL;
        for (char *q = buf; *q; q++) if (*q == '/' || *q == '\\') s1 = q;
        if (s1) {
            *s1 = 0;
            char *s2 = NULL;
            for (char *q = buf; *q; q++) if (*q == '/' || *q == '\\') s2 = q;
            if (s2) *s2 = 0;
            snprintf(root, sizeof root, "%s", buf);
        } else {
            snprintf(root, sizeof root, "/data/adb/modules/freqforge");
        }
    }
    Paths p;
    paths_init(&p, root);
    srand((unsigned)time(NULL) ^ (unsigned)getpid());

    if (!strcmp(argv[1], "step")) return cmd_step(&p);
    if (!strcmp(argv[1], "thermal")) return cmd_thermal();
    if (!strcmp(argv[1], "status")) return cmd_status(&p);
    if (!strcmp(argv[1], "reset")) return cmd_reset(&p);
    if (!strcmp(argv[1], "q")) return cmd_q(&p, argc - 2, argv + 2);
    if (!strcmp(argv[1], "selftest")) {
        int n = argc > 2 ? atoi(argv[2]) : 200;
        if (n <= 0) n = 200;
        return run_selftest(&p, n);
    }
    usage();
    return 1;
}
