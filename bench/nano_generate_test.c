// CPU-only differential test for nano_generate (src/aarch64/nano_generate.S).
// Links REAL nano_prompt_step, nano_plan, nano_params, nano_window, nano_credit,
// nano_init_draw, nano_commit_ids, nano_suffix; mocks ONLY nano_tree_run,
// nano_emit, nano_linear, autorelease pool, and callbacks (drop/draft/target).
// Compares against an independent C reference mirroring generate() in src/metal/nano.m.
#include <assert.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BATCH 512
#define VERIFY 4
#define EOS_ID 2u

typedef struct {
    float temp, minP, topP, penalty;
    unsigned topK, window;
} Sampling;

typedef struct {
    float *logits;
    int32_t *ids;
    const Sampling *sampling;
    uint64_t *rng;
    const volatile int *cancelled;
    unsigned eos;
    float logMinP;
    unsigned best;
    float mass;
} LinearDraw;

typedef struct {
    unsigned path[8], copy, spec, cycles, prepareUntil, graph, width, draws;
} NanoPlan;

typedef struct {
    unsigned span, assistant, eos, tile, remain, width, tail, activeTile;
} NanoSpanState;

typedef struct {
    LinearDraw *linear;
    unsigned *params, *control, *ballots;
    const void *table;
    unsigned *ahead;
    void **prepared;
    void (*drop)(void);
    void (*draft)(unsigned, unsigned *);
    void (*target)(unsigned, unsigned, unsigned, unsigned, unsigned);
    unsigned pos, prompt, end, policy, spanFlags, tile, adaptive, threshold, cost;
    float radius;
    void *queue;
    void *ranges;
    unsigned treeFlags, discard;
    char *output;
    unsigned last;
} NanoGeneration;

_Static_assert(sizeof(Sampling) == 24 && offsetof(Sampling, topK) == 16 &&
               offsetof(Sampling, window) == 20 &&
               offsetof(LinearDraw, eos) == 40 && offsetof(LinearDraw, mass) == 52 &&
               sizeof(NanoSpanState) == 32 && offsetof(NanoSpanState, remain) == 16 &&
               offsetof(NanoPlan, copy) == 32 && offsetof(NanoPlan, draws) == 56 &&
               offsetof(NanoGeneration, drop) == 56 && offsetof(NanoGeneration, target) == 72 &&
               offsetof(NanoGeneration, pos) == 80 && offsetof(NanoGeneration, radius) == 116 &&
               offsetof(NanoGeneration, ranges) == 128 && offsetof(NanoGeneration, output) == 144 &&
               offsetof(NanoGeneration, last) == 152,
               "ASM NanoGeneration ABI mismatch");

// Real ASM symbols linked from src/aarch64/{nano_generate,nano_sample,nano_draw}.S
extern int nano_generate(NanoGeneration *);
extern unsigned nano_prompt_step(const int32_t *, unsigned, unsigned, NanoSpanState *, unsigned);
extern void nano_plan(const int32_t *, unsigned, unsigned, unsigned, unsigned, NanoPlan *);
extern void nano_params(unsigned *, const void *, unsigned, unsigned, unsigned);
extern void nano_init_draw(uint64_t *, unsigned *, unsigned, unsigned, unsigned, float, float, float);
extern unsigned nano_commit_ids(int32_t *, const unsigned *, unsigned, uint64_t *, const uint64_t *);
extern unsigned nano_window(unsigned[2], unsigned, unsigned, unsigned);
extern int nano_credit(int, unsigned, unsigned, unsigned);

// Recorded event log shared identically by ASM and C runs.
typedef enum {
    EV_DROP = 1,
    EV_DRAFT = 2,
    EV_TARGET = 3,
    EV_LINEAR = 4,
    EV_TREE = 5,
    EV_EMIT = 6,
} EventKind;

typedef struct {
    EventKind kind;
    unsigned a, b, c, d, e;
    unsigned aux[8];
    unsigned aux_n;
    uintptr_t ptr1, ptr2;
} LogEvent;

typedef struct {
    LogEvent ev[1024];
    unsigned n;
} EventLog;

// Deterministic scripted mock environment
typedef struct {
    EventLog log;
    int pool_depth;
    int pool_pushes;
    int pool_pops;
    void *pool_tokens[64];

    // Mock state pointers mirrored into NanoGeneration
    unsigned *params;
    unsigned *control;
    unsigned *ballots;
    unsigned *ahead;
    void **prepared;
    volatile int *cancelled;
    int32_t *ids;

    // Scripted behaviors
    unsigned step_idx;
    unsigned tree_call;
    unsigned linear_call;
    unsigned emit_call;

    // Scripted outputs for nano_linear (emitted count per call, or 0 for error)
    // and token stream generator.
    unsigned linear_emit_counts[64];
    int32_t  linear_tokens[64][8];
    unsigned tree_emit_counts[64];
    int32_t  tree_tokens[64][8];
    unsigned tree_discards[64];

    int fail_tree_at;       // 0-based tree_call to return 0 (-1 = never)
    int fail_linear_at;     // 0-based linear_call to return 0 (-1 = never)
    int fail_emit_at;       // 0-based emit_call to return -1 (-1 = never)
    int corrupt_ctl_at;     // 0-based tree_call to write invalid ctl[0] / bad token (-1 = never)
    int corrupt_ctl_mode;   // 1: count=0, 2: count>limit, 3: token>=262144
    int cancel_on_target;   // 0-based target call to set *cancelled=1 (-1 = never)
    int cancel_on_emit;     // 0-based emit call to set *cancelled=1 (-1 = never)
    int arm_prepared_on_ahead; // if 1, target sets *prepared = sentinel whenever *ahead != 0
} MockEnv;

static MockEnv *g_env = NULL;
static char g_sentinel_prepared;
static char g_sentinel_table;
static char g_sentinel_queue;
static char g_sentinel_ranges;

static void log_push(LogEvent ev) {
    assert(g_env != NULL && g_env->log.n < 1024);
    g_env->log.ev[g_env->log.n++] = ev;
}

// Mock ObjC autorelease pool (pure C, verifies balanced LIFO push/pop!)
void *objc_autoreleasePoolPush(void) {
    assert(g_env != NULL && g_env->pool_depth < 64);
    void *tok = (void *)(uintptr_t)(0xA000u + (unsigned)g_env->pool_pushes);
    g_env->pool_tokens[g_env->pool_depth++] = tok;
    g_env->pool_pushes++;
    return tok;
}

void objc_autoreleasePoolPop(void *tok) {
    assert(g_env != NULL && g_env->pool_depth > 0);
    void *expected = g_env->pool_tokens[--g_env->pool_depth];
    assert(tok == expected);
    g_env->pool_pops++;
}

// Mock callbacks
static void mock_drop(void) {
    assert(*g_env->prepared != NULL);
    *g_env->prepared = NULL;
    LogEvent ev = {.kind = EV_DROP};
    log_push(ev);
}

static void mock_draft(unsigned pos, unsigned *path) {
    // Populate deterministic draft proposals path[1..3] (keeping path[0] = ids[pos]).
    path[1] = 1000u + (pos & 255u);
    path[2] = 1001u + (pos & 255u);
    path[3] = 1002u + (pos & 255u);
    LogEvent ev = {.kind = EV_DRAFT, .a = pos, .aux_n = 4};
    for (unsigned i = 0; i < 4; i++) ev.aux[i] = path[i];
    log_push(ev);
}

static void mock_target(unsigned index, unsigned end, unsigned skipHead,
                        unsigned tile, unsigned drafting) {
    LogEvent ev = {
        .kind = EV_TARGET,
        .a = index, .b = end, .c = skipHead, .d = tile, .e = drafting,
    };
    // Record key params words written by REAL nano_params + *ahead!
    ev.aux[0] = g_env->params[0];
    ev.aux[1] = g_env->params[1];
    ev.aux[2] = g_env->params[2 * BATCH];     // width
    ev.aux[3] = g_env->params[2 * BATCH + 1]; // spec
    ev.aux[4] = *g_env->ahead;
    ev.aux_n = 5;
    log_push(ev);

    if (g_env->arm_prepared_on_ahead && *g_env->ahead != 0) {
        *g_env->prepared = &g_sentinel_prepared;
    }
    if (g_env->cancel_on_target == (int)g_env->step_idx) {
        *g_env->cancelled = 1;
    }
    g_env->step_idx++;
}

// Mock nano_linear (overrides hidden _nano_linear from nano_sample.o)
unsigned nano_linear(LinearDraw *lin, unsigned anchor, const unsigned *path,
                     unsigned draws, const unsigned *masks) {
    unsigned call = g_env->linear_call++;
    LogEvent ev = {
        .kind = EV_LINEAR,
        .a = anchor,
        .b = draws,
        .c = masks != NULL ? 1u : 0u,
        .d = path[0],
        .e = lin->eos,
        .ptr1 = (uintptr_t)masks,
    };
    unsigned copy_n = draws < 8 ? draws : 8;
    for (unsigned i = 0; i < copy_n; i++) ev.aux[i] = path[i];
    ev.aux_n = copy_n;
    log_push(ev);

    if (g_env->fail_linear_at == (int)call) return 0;

    unsigned cnt = (call < 64 && g_env->linear_emit_counts[call])
        ? g_env->linear_emit_counts[call] : 1u;
    if (cnt > draws) cnt = draws;
    for (unsigned i = 0; i < cnt; i++) {
        int32_t tok = (call < 64 && g_env->linear_tokens[call][i] >= 0)
            ? g_env->linear_tokens[call][i]
            : (int32_t)(5000u + anchor + i);
        lin->ids[anchor + i] = tok;
        if ((unsigned)tok == lin->eos) {
            cnt = i + 1;
            break;
        }
    }
    return cnt;
}

// Mock nano_tree_run
int nano_tree_run(void *queue, void *ranges, unsigned pos, unsigned cycles, unsigned flags) {
    unsigned call = g_env->tree_call++;
    // Verify params[0..1] were written before nano_tree_run and control was initialized by nano_init_draw!
    assert(g_env->params[0] == (unsigned)g_env->ids[pos]);
    assert(g_env->params[1] == pos);
    assert(g_env->control[0] == 0); // nano_init_draw clears emitted count

    LogEvent ev = {
        .kind = EV_TREE,
        .a = pos, .b = cycles, .c = flags,
        .d = g_env->params[0], .e = g_env->control[1], // control[1] = width (cycles*4) or eos from init_draw
        .ptr1 = (uintptr_t)queue,
        .ptr2 = (uintptr_t)ranges,
    };
    // Snapshot control[0..4] written by REAL nano_init_draw to verify radius/temp/logMinP/eos/width!
    for (unsigned i = 0; i < 5; i++) ev.aux[i] = g_env->control[i];
    ev.aux_n = 5;
    log_push(ev);

    if (g_env->fail_tree_at == (int)call) return 0;

    unsigned max_emit = cycles * VERIFY;
    unsigned cnt = (call < 64 && g_env->tree_emit_counts[call])
        ? g_env->tree_emit_counts[call] : 2u;
    if (cnt > max_emit) cnt = max_emit;

    g_env->control[0] = cnt;
    g_env->control[29] = (call < 64) ? g_env->tree_discards[call] : 0u;
    for (unsigned i = 0; i < cnt; i++) {
        int32_t tok = (call < 64 && g_env->tree_tokens[call][i] >= 0)
            ? g_env->tree_tokens[call][i]
            : (int32_t)(6000u + pos + i);
        g_env->control[12 + i] = (unsigned)tok;
    }

    if (g_env->corrupt_ctl_at == (int)call) {
        if (g_env->corrupt_ctl_mode == 1) g_env->control[0] = 0;
        else if (g_env->corrupt_ctl_mode == 2) g_env->control[0] = max_emit + 1;
        else if (g_env->corrupt_ctl_mode == 3) g_env->control[12] = 262144u;
    }
    return 1;
}

// Mock nano_emit
int nano_emit(const void *table, const int32_t *rows, char *wire,
              unsigned n, unsigned eos, unsigned binaryWire) {
    unsigned call = g_env->emit_call++;
    assert(n >= 1 && n <= 8);
    LogEvent ev = {
        .kind = EV_EMIT,
        .a = n, .b = eos, .c = binaryWire,
        .ptr1 = (uintptr_t)table,
        .ptr2 = (uintptr_t)wire,
        .aux_n = n,
    };
    for (unsigned i = 0; i < n; i++) ev.aux[i] = (unsigned)rows[i];
    log_push(ev);

    if (g_env->fail_emit_at == (int)call) return -1;
    if (g_env->cancel_on_emit == (int)call) {
        *g_env->cancelled = 1;
    }
    return 1;
}

// Independent C reference mirroring generate() in src/metal/nano.m:2317-2490.
static int ref_generate(NanoGeneration *st) {
    int32_t *ids = st->linear->ids;
    unsigned pos = st->pos;
    unsigned prompt = st->prompt;
    unsigned end = st->end;
    unsigned policy = st->policy;
    unsigned eos = st->linear->eos;

    NanoSpanState span = {0, 0, eos, st->tile, 0, 0, 0, 0};
    NanoPlan plan;
    unsigned window[2] = {0, 0};
    int credit = 112;
    unsigned last_emitted = 0;

    while (pos < end && !*st->linear->cancelled) {
        void *pool = objc_autoreleasePoolPush();
        unsigned width = nano_prompt_step(ids, pos, prompt, &span, st->spanFlags);
        unsigned flags = policy | ((span.remain != 0u) << 5) | (span.tail << 6);
        nano_plan(ids, pos, end, width, flags, &plan);

        if (plan.spec && *st->prepared) {
            st->drop();
        }
        *st->ahead = plan.prepareUntil;

        unsigned first_out = 0;
        if (plan.cycles) {
            st->params[0] = (unsigned)ids[pos];
            st->params[1] = pos;
            uint64_t seeds[9];
            seeds[0] = *st->linear->rng;
            nano_init_draw(seeds, st->control, plan.cycles * VERIFY, eos, 0,
                           st->radius, st->linear->sampling->temp, st->linear->logMinP);
            if (!nano_tree_run(st->queue, st->ranges, pos, plan.cycles, st->treeFlags)) {
                objc_autoreleasePoolPop(pool);
                return 0;
            }
            first_out = pos + 1;
            st->discard = st->control[29];
            unsigned n = nano_commit_ids(
                ids + first_out, st->control, plan.cycles * VERIFY,
                st->linear->sampling->temp > 0.f ? st->linear->rng : NULL, seeds);
            if (!n) {
                objc_autoreleasePoolPop(pool);
                return 0;
            }
            last_emitted = n;
        } else {
            if (plan.spec && !plan.copy) {
                st->draft(pos, plan.path);
            }
            const void *src = plan.spec ? (const void *)plan.path : (const void *)(ids + pos);
            nano_params(st->params, src, pos, plan.width, plan.spec);
            pos += plan.width;
            st->target(plan.graph, pos, pos < prompt ? 1u : 0u, span.activeTile, (policy >> 1) & 1u);
            if (pos < prompt) {
                objc_autoreleasePoolPop(pool);
                continue;
            }
            first_out = pos - plan.draws + 1;
            const unsigned *masks = (plan.graph == 0 || span.tail) ? st->ballots : NULL;
            unsigned n = nano_linear(st->linear, first_out, plan.path, plan.draws, masks);
            if (!n) {
                objc_autoreleasePoolPop(pool);
                return 0;
            }
            last_emitted = n;
        }

        pos = first_out + last_emitted - 1;
        if (nano_emit(st->table, ids + first_out, st->output, last_emitted, eos, 1) < 0) {
            objc_autoreleasePoolPop(pool);
            return 0;
        }
        if ((unsigned)ids[pos] == eos) {
            objc_autoreleasePoolPop(pool);
            break;
        }
        if (st->adaptive && plan.spec && !plan.copy) {
            if (plan.cycles) {
                if (st->cost) {
                    credit = nano_credit(credit, last_emitted, plan.cycles, st->cost);
                    if (credit <= 0) policy &= ~2u;
                } else {
                    if (!nano_window(window, plan.cycles, last_emitted - plan.cycles, st->threshold))
                        policy &= ~2u;
                }
            } else {
                if (!nano_window(window, 1, last_emitted - 1, 6))
                    policy &= ~2u;
            }
        }
        objc_autoreleasePoolPop(pool);
    }

    st->pos = pos;
    st->policy = policy;
    st->last = last_emitted ? (unsigned)ids[pos] : 0u;
    return 1;
}

typedef struct {
    const char *name;
    int32_t prompt_ids[512];
    unsigned prompt_len;
    unsigned init_pos;
    unsigned limit;
    unsigned policy;
    unsigned spanFlags;
    unsigned tile;
    unsigned adaptive;
    unsigned threshold;
    unsigned cost;
    float temp;
    float radius;
    int use_ballots;
    int init_prepared;
    int init_cancelled;
    MockEnv script;
} Scenario;

static void init_script_defaults(MockEnv *m) {
    memset(m, 0, sizeof(*m));
    for (unsigned i = 0; i < 64; i++) {
        for (unsigned j = 0; j < 8; j++) {
            m->linear_tokens[i][j] = -1;
            m->tree_tokens[i][j] = -1;
        }
    }
    m->fail_tree_at = -1;
    m->fail_linear_at = -1;
    m->fail_emit_at = -1;
    m->corrupt_ctl_at = -1;
    m->cancel_on_target = -1;
    m->cancel_on_emit = -1;
}

static uint64_t g_scenarios_passed = 0;
static uint64_t g_total_events = 0;

static int compare_logs(const EventLog *a, const EventLog *b, const char *name, int fatal) {
    if (a->n != b->n) {
        if (fatal) {
            fprintf(stderr, "LOG COUNT MISMATCH (%s): ref=%u asm=%u\n", name, a->n, b->n);
            exit(1);
        }
        return 0;
    }
    for (unsigned i = 0; i < a->n; i++) {
        if (memcmp(&a->ev[i], &b->ev[i], sizeof(LogEvent)) != 0) {
            if (fatal) {
                const LogEvent *ea = &a->ev[i], *eb = &b->ev[i];
                fprintf(stderr,
                        "EVENT MISMATCH (%s) #%u: ref(k=%d %u,%u,%u,%u,%u n=%u) vs asm(k=%d %u,%u,%u,%u,%u n=%u)\n",
                        name, i, ea->kind, ea->a, ea->b, ea->c, ea->d, ea->e, ea->aux_n,
                        eb->kind, eb->a, eb->b, eb->c, eb->d, eb->e, eb->aux_n);
                exit(1);
            }
            return 0;
        }
    }
    return 1;
}

typedef struct {
    int rc;
    unsigned final_pos;
    unsigned final_policy;
    unsigned final_discard;
    unsigned final_last;
    unsigned drop_calls;
    unsigned draft_calls;
    unsigned target_calls;
    unsigned linear_calls;
    unsigned linear_masked_calls;
    unsigned linear_unmasked_calls;
    unsigned tree_calls;
    unsigned emit_calls;
    unsigned copy_target_calls;
    unsigned history_tile_calls;
    int rng_changed;
} RunStats;

static RunStats run_scenario(const Scenario *sc) {
    static int32_t ids_ref[2048], ids_asm[2048];
    static unsigned params_ref[2 * BATCH + 8], params_asm[2 * BATCH + 8];
    static unsigned ctl_ref[64], ctl_asm[64];
    static unsigned ballots_buf[16] = {1, 2, 3, 4};
    static char out_ref[256], out_asm[256];

    Sampling samp = {sc->temp, 0.005f, 1.0f, 1.0f, 0, 64};

    // Setup identical initial state for C reference and ASM
    MockEnv env_ref = sc->script;
    MockEnv env_asm = sc->script;
    memset(ids_ref, 0, sizeof(ids_ref));
    memset(ids_asm, 0, sizeof(ids_asm));
    memcpy(ids_ref, sc->prompt_ids, sc->prompt_len * sizeof(int32_t));
    memcpy(ids_asm, sc->prompt_ids, sc->prompt_len * sizeof(int32_t));
    memset(params_ref, 0xCC, sizeof(params_ref));
    memset(params_asm, 0xCC, sizeof(params_asm));
    memset(ctl_ref, 0, sizeof(ctl_ref));
    memset(ctl_asm, 0, sizeof(ctl_asm));

    uint64_t rng_ref = 0x123456789abcdef1ULL;
    uint64_t rng_asm = rng_ref;
    volatile int cancel_ref = sc->init_cancelled;
    volatile int cancel_asm = sc->init_cancelled;
    unsigned ahead_ref = 0, ahead_asm = 0;
    void *prep_ref = sc->init_prepared ? &g_sentinel_prepared : NULL;
    void *prep_asm = sc->init_prepared ? &g_sentinel_prepared : NULL;

    LinearDraw lin_ref = {NULL, ids_ref, &samp, &rng_ref, &cancel_ref, EOS_ID, -5.2983174f, 0, 1.f};
    LinearDraw lin_asm = {NULL, ids_asm, &samp, &rng_asm, &cancel_asm, EOS_ID, -5.2983174f, 0, 1.f};

    NanoGeneration st_ref = {
        &lin_ref, params_ref, ctl_ref, sc->use_ballots ? ballots_buf : NULL,
        &g_sentinel_table, &ahead_ref, &prep_ref, mock_drop, mock_draft, mock_target,
        sc->init_pos, sc->prompt_len, sc->prompt_len + sc->limit - 1u,
        sc->policy, sc->spanFlags, sc->tile, sc->adaptive, sc->threshold, sc->cost,
        sc->radius, &g_sentinel_queue, &g_sentinel_ranges, 5u, 0u, out_ref, 999u,
    };
    NanoGeneration st_asm = st_ref;
    st_asm.linear = &lin_asm;
    st_asm.params = params_asm;
    st_asm.control = ctl_asm;
    st_asm.ahead = &ahead_asm;
    st_asm.prepared = &prep_asm;
    st_asm.output = out_asm;

    env_ref.params = params_ref; env_ref.control = ctl_ref; env_ref.ballots = st_ref.ballots;
    env_ref.ahead = &ahead_ref; env_ref.prepared = &prep_ref; env_ref.cancelled = &cancel_ref; env_ref.ids = ids_ref;
    env_asm.params = params_asm; env_asm.control = ctl_asm; env_asm.ballots = st_asm.ballots;
    env_asm.ahead = &ahead_asm; env_asm.prepared = &prep_asm; env_asm.cancelled = &cancel_asm; env_asm.ids = ids_asm;

    // 1. Run independent C reference
    g_env = &env_ref;
    int rc_ref = ref_generate(&st_ref);
    assert(env_ref.pool_depth == 0 && env_ref.pool_pushes == env_ref.pool_pops);

    // 2. Run REAL ARM64 ASM nano_generate (preserving output ptr comparison by resetting to same ptr? compare fields separately!)
    // Actually pass out_ref to both so ptr2 in EV_EMIT matches identically!
    st_asm.output = out_ref;
    g_env = &env_asm;
    int rc_asm = nano_generate(&st_asm);
    assert(env_asm.pool_depth == 0 && env_asm.pool_pushes == env_asm.pool_pops);
    g_env = NULL;

    // 3. Compare EVERY output, state mutation, pool balance, RNG, IDs, and event log!
    if (rc_ref != rc_asm) {
        fprintf(stderr, "RET MISMATCH (%s): ref=%d asm=%d\n", sc->name, rc_ref, rc_asm);
        exit(1);
    }
    assert(env_ref.pool_pushes == env_asm.pool_pushes);
    compare_logs(&env_ref.log, &env_asm.log, sc->name, 1);

    if (rc_ref == 1) {
        assert(st_ref.pos == st_asm.pos);
        assert(st_ref.policy == st_asm.policy);
        assert(st_ref.discard == st_asm.discard);
        assert(st_ref.last == st_asm.last);
    }
    assert(ahead_ref == ahead_asm);
    assert(prep_ref == prep_asm);
    assert(rng_ref == rng_asm);
    assert(memcmp(ids_ref, ids_asm, sizeof(ids_ref)) == 0);

    g_scenarios_passed++;
    g_total_events += env_asm.log.n;

    RunStats st = {0};
    st.rc = rc_asm;
    st.final_pos = st_asm.pos;
    st.final_policy = st_asm.policy;
    st.final_discard = st_asm.discard;
    st.final_last = st_asm.last;
    st.rng_changed = (rng_asm != 0x123456789abcdef1ULL);
    for (unsigned i = 0; i < env_asm.log.n; i++) {
        const LogEvent *e = &env_asm.log.ev[i];
        switch (e->kind) {
            case EV_DROP: st.drop_calls++; break;
            case EV_DRAFT: st.draft_calls++; break;
            case EV_TARGET:
                st.target_calls++;
                if (e->d != 0) st.history_tile_calls++;
                if ((e->a == 3 || e->a == 4) && e->aux[3] == 1) st.copy_target_calls++;
                break;
            case EV_LINEAR:
                st.linear_calls++;
                if (e->c) st.linear_masked_calls++;
                else st.linear_unmasked_calls++;
                break;
            case EV_TREE: st.tree_calls++; break;
            case EV_EMIT: st.emit_calls++; break;
        }
    }
    return st;
}

static Scenario make_base_scenario(const char *name) {
    Scenario sc;
    memset(&sc, 0, sizeof(sc));
    sc.name = name;
    init_script_defaults(&sc.script);
    sc.prompt_ids[0] = 1;
    for (unsigned i = 1; i < 12; i++) sc.prompt_ids[i] = (int32_t)(100 + i);
    sc.prompt_len = 12;
    sc.limit = 12;
    sc.tile = 48;
    sc.threshold = 6;
    sc.temp = 1.0f;
    sc.radius = 0.05f;
    return sc;
}

static void test_all_scenarios(void) {
    // 1. Multi-turn history prefill (exactHistory + batchTail + historyTile=48 + cached prefix) -> single decode -> EOS
    {
        Scenario sc = make_base_scenario("history_multiturn_eos");
        unsigned p = 0;
        sc.prompt_ids[p++] = 1;
        sc.prompt_ids[p++] = 3;
        for (unsigned i = 0; i < 14; i++) sc.prompt_ids[p++] = 200 + (int32_t)i;
        sc.prompt_ids[p++] = 4; // start assistant turn (70 tokens -> exercises 64..79 split rule!)
        for (unsigned i = 0; i < 70; i++) sc.prompt_ids[p++] = 300 + (int32_t)i;
        sc.prompt_ids[p++] = EOS_ID;
        sc.prompt_ids[p++] = 3;
        for (unsigned i = 0; i < 40; i++) sc.prompt_ids[p++] = 400 + (int32_t)i;
        sc.prompt_ids[p++] = 8; // [8,7] does not split
        sc.prompt_ids[p++] = 7;
        for (unsigned i = 0; i < 5; i++) sc.prompt_ids[p++] = 500 + (int32_t)i;
        sc.prompt_ids[p++] = 4; // ends user turn; remaining 5 tokens below form a prompt tail (tail==1)!
        for (unsigned i = 0; i < 5; i++) sc.prompt_ids[p++] = 600 + (int32_t)i;
        sc.prompt_len = p;
        sc.limit = 10;
        sc.policy = (1u << 4); // ahead=1, no draft
        sc.spanFlags = 3u;     // batchTail | exactHistory
        sc.tile = 48;
        sc.use_ballots = 1;
        sc.script.arm_prepared_on_ahead = 1;
        sc.script.linear_tokens[3][0] = EOS_ID; // EOS on 4th generated token
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.final_last == EOS_ID);
        assert(rs.history_tile_calls >= 2);   // assistant turn tiled with tile=48
        assert(rs.linear_masked_calls >= 4);  // single + prompt tail received ballots

        // Same prompt starting mid-assistant-span (cached prefix)
        sc.name = "history_cached_prefix";
        sc.init_pos = 25;
        rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.final_last == EOS_ID && rs.history_tile_calls >= 1);
    }

    // 2. Suffix copying (nano_suffix, both copy=4 and copy=8) + dropPrepared + adaptive must NOT penalize copy!
    {
        Scenario sc = make_base_scenario("suffix_copy_and_drop");
        // Long repeating block so nano_suffix finds a >=8-token match and triggers copy=8 (copyBlock)!
        int32_t seq[] = {
            1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93, 94, 95, 96, 97, 98,
            10, 20, 30, 40, 50, 60, 70, 80
        };
        unsigned slen = (unsigned)(sizeof(seq) / sizeof(seq[0]));
        memcpy(sc.prompt_ids, seq, sizeof(seq));
        sc.prompt_len = slen;
        sc.init_pos = slen - 1;
        sc.limit = 20;
        sc.policy = 1u | (1u << 4); // draftPath=1, drafting=0, ahead=1 -> copy still eligible!
        sc.adaptive = 1;
        sc.use_ballots = 1;
        sc.init_prepared = 1;
        sc.script.arm_prepared_on_ahead = 1;
        sc.script.linear_emit_counts[0] = 1;
        sc.script.linear_tokens[0][0] = 90; // matches suffix -> triggers copy on next step!
        sc.script.linear_emit_counts[1] = 4; // 4 copied tokens accepted
        sc.script.linear_tokens[1][0] = 91;
        sc.script.linear_tokens[1][1] = 92;
        sc.script.linear_tokens[1][2] = 93;
        sc.script.linear_tokens[1][3] = 94;
        sc.script.linear_emit_counts[2] = 1;
        sc.script.linear_tokens[2][0] = EOS_ID;
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.final_last == EOS_ID);
        assert(rs.copy_target_calls >= 1 && rs.drop_calls >= 1 && rs.draft_calls == 0);
        assert(rs.linear_unmasked_calls >= 1); // spec copyBlock/verify does NOT pass ballots!
    }

    // 3. Linear DFlash + adaptive window disable (misses of accepted=0 -> drafting flips 1->0!)
    {
        Scenario sc = make_base_scenario("linear_dflash_adapt_disable");
        sc.init_pos = 11;
        sc.limit = 45;
        sc.policy = 1u | 2u | (1u << 4); // draftPath=1, drafting=1, tree=0, ahead=1
        sc.adaptive = 1;
        sc.init_prepared = 1;
        sc.script.arm_prepared_on_ahead = 1;
        // Every linear draft step returns 1 token (0 accepted draft tokens) -> window disables drafting!
        for (unsigned i = 0; i < 40; i++) sc.script.linear_emit_counts[i] = 1;
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.draft_calls >= 1);
        assert((rs.final_policy & 2u) == 0); // drafting disabled by nano_window!
    }

    // 4. Tree mode (cycles=1, greedy temp=0, EOS mid-batch, discard=1)
    {
        Scenario sc = make_base_scenario("tree_cycles1_greedy_eos_discard");
        sc.init_pos = 11;
        sc.limit = 20;
        sc.policy = 1u | 2u | 4u; // draftPath=1, drafting=1, tree=1, queue=0
        sc.temp = 0.0f;
        sc.radius = 0.0f;
        sc.init_prepared = 1;
        sc.script.tree_emit_counts[0] = 3;
        sc.script.tree_discards[0] = 0;
        sc.script.tree_emit_counts[1] = 2;
        sc.script.tree_tokens[1][0] = 777;
        sc.script.tree_tokens[1][1] = EOS_ID;
        sc.script.tree_discards[1] = 1;
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.tree_calls == 2 && rs.drop_calls == 1);
        assert(rs.final_last == EOS_ID && rs.final_discard == 1 && !rs.rng_changed);
    }

    // 5. Tree queued (cycles=2, temp>0 RNG update, adaptive nano_window disable with threshold=5 & 6)
    for (unsigned thresh = 5; thresh <= 6; thresh++) {
        Scenario sc = make_base_scenario(thresh == 5 ? "tree_queue_adapt_window5" : "tree_queue_adapt_window6");
        sc.init_pos = 11;
        sc.limit = 80;
        sc.policy = 1u | 2u | 4u | 8u | 16u; // draftPath|drafting|tree|queue|ahead
        sc.adaptive = 1;
        sc.threshold = thresh;
        sc.cost = 0; // use nano_window!
        sc.temp = 0.8f;
        sc.use_ballots = 1;
        sc.script.arm_prepared_on_ahead = 1;
        // Low acceptance (2 tokens for 2 cycles -> 0 accepted) forces nano_window to cut drafting!
        for (unsigned i = 0; i < 32; i++) sc.script.tree_emit_counts[i] = 2;
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.tree_calls >= 1 && rs.rng_changed);
        assert((rs.final_policy & 2u) == 0); // drafting disabled by nano_window!
    }

    // 6. Tree adaptive nano_credit disable (cost=32, credit=112 -> <=0 cuts drafting!)
    {
        Scenario sc = make_base_scenario("tree_adapt_credit_disable");
        sc.init_pos = 11;
        sc.limit = 60;
        sc.policy = 1u | 2u | 4u | 8u | 16u;
        sc.adaptive = 1;
        sc.cost = 32; // use nano_credit!
        sc.temp = 1.0f;
        for (unsigned i = 0; i < 32; i++) sc.script.tree_emit_counts[i] = 2; // 0 extra accepted per 2 cycles
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.tree_calls >= 1 && rs.rng_changed);
        assert((rs.final_policy & 2u) == 0); // drafting disabled by nano_credit!
    }

    // 7. Cancellation scenarios: before start, mid-prefill, mid-decode (target & emit)
    {
        Scenario sc = make_base_scenario("cancel_before_start");
        sc.init_cancelled = 1;
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.emit_calls == 0 && rs.final_last == 0);

        sc = make_base_scenario("cancel_mid_prefill");
        sc.prompt_len = 80;
        for (unsigned i = 1; i < 80; i++) sc.prompt_ids[i] = 200 + (int32_t)i;
        sc.prompt_ids[35] = 4; // splits prompt at 36 < 80 so target #0 is strictly mid-prefill!
        sc.spanFlags = 3u;
        sc.script.cancel_on_target = 0; // cancel on very first prefill chunk!
        rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.target_calls == 1 && rs.emit_calls == 0 && rs.final_last == 0);

        sc = make_base_scenario("cancel_after_emit_tree");
        sc.init_pos = 11;
        sc.limit = 30;
        sc.policy = 1u | 2u | 4u;
        sc.script.cancel_on_emit = 1; // cancel after 2nd emit (1st is prompt tail, 2nd is tree)
        rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.emit_calls == 2 && rs.tree_calls == 1 && rs.final_last != 0);
    }

    // 8. Zero-iteration budget (pos == end initially -> last == 0, returns 1)
    {
        Scenario sc = make_base_scenario("zero_budget_pos_eq_end");
        sc.init_pos = 12;
        sc.prompt_len = 12;
        sc.limit = 1; // end = 12 == init_pos
        RunStats rs = run_scenario(&sc);
        assert(rs.rc == 1 && rs.emit_calls == 0 && rs.final_last == 0);
    }

    // 9. All error paths (must return 0 AND balance autorelease pool!)
    {
        Scenario sc = make_base_scenario("err_linear_zero");
        sc.init_pos = 11;
        sc.script.fail_linear_at = 0;
        assert(run_scenario(&sc).rc == 0);

        sc = make_base_scenario("err_emit_linear");
        sc.init_pos = 11;
        sc.script.fail_emit_at = 0;
        assert(run_scenario(&sc).rc == 0);

        sc = make_base_scenario("err_tree_run_zero");
        sc.init_pos = 11;
        sc.limit = 20;
        sc.policy = 1u | 2u | 4u;
        sc.script.fail_tree_at = 0;
        assert(run_scenario(&sc).rc == 0);

        sc = make_base_scenario("err_emit_tree");
        sc.init_pos = 11;
        sc.limit = 20;
        sc.policy = 1u | 2u | 4u;
        sc.script.fail_emit_at = 1; // fail on tree emit (after prompt tail emit #0)
        assert(run_scenario(&sc).rc == 0);

        for (int cm = 1; cm <= 3; cm++) {
            sc = make_base_scenario(cm == 1 ? "err_commit_zero" : cm == 2 ? "err_commit_gt_limit" : "err_commit_bad_tok");
            sc.init_pos = 11;
            sc.limit = 20;
            sc.policy = 1u | 2u | 4u;
            sc.script.corrupt_ctl_at = 0;
            sc.script.corrupt_ctl_mode = cm;
            assert(run_scenario(&sc).rc == 0);
        }
    }
}

// Verify AAPCS64 callee-saved registers (x19..x28, d8..d15, sp) on both success and error paths.
static void test_abi_preservation(void) {
    static int32_t ids[64];
    static unsigned params[2 * BATCH + 8], ctl[64];
    static char out_buf[256];
    Sampling samp = {1.0f, 0.005f, 1.0f, 1.0f, 0, 64};

    for (int mode = 0; mode < 2; mode++) {
        MockEnv env;
        init_script_defaults(&env);
        if (mode == 1) env.fail_tree_at = 0;
        ids[0] = 1;
        for (unsigned i = 1; i < 12; i++) ids[i] = 100 + (int32_t)i;
        uint64_t rng = 0x5555aaaaULL;
        volatile int cancelled = 0;
        unsigned ahead = 0;
        void *prep = NULL;
        LinearDraw lin = {NULL, ids, &samp, &rng, &cancelled, EOS_ID, -5.f, 0, 1.f};
        NanoGeneration st = {
            &lin, params, ctl, NULL, &g_sentinel_table, &ahead, &prep,
            mock_drop, mock_draft, mock_target,
            11, 12, 20, 1u | 2u | 4u, 0, 48, 1, 6, 0, 0.05f,
            &g_sentinel_queue, &g_sentinel_ranges, 7u, 0u, out_buf, 0u,
        };
        env.params = params; env.control = ctl; env.ahead = &ahead;
        env.prepared = &prep; env.cancelled = &cancelled; env.ids = ids;
        env.tree_emit_counts[0] = 2;
        env.tree_tokens[0][1] = EOS_ID;
        g_env = &env;

        register uint64_t r0 __asm__("x0") = (uint64_t)(uintptr_t)&st;
        register uint64_t r_ok __asm__("x9") = 0;
        __asm__ volatile(
            "stp x19, x20, [sp, #-144]!\n"
            "stp x21, x22, [sp, #16]\n"
            "stp x23, x24, [sp, #32]\n"
            "stp x25, x26, [sp, #48]\n"
            "stp x27, x28, [sp, #64]\n"
            "stp d8,  d9,  [sp, #80]\n"
            "stp d10, d11, [sp, #96]\n"
            "stp d12, d13, [sp, #112]\n"
            "stp d14, d15, [sp, #128]\n"
            "mov x19, #0x111\n"
            "mov x20, #0x222\n"
            "mov x21, #0x333\n"
            "mov x22, #0x444\n"
            "mov x23, #0x555\n"
            "mov x24, #0x666\n"
            "mov x25, #0x777\n"
            "mov x26, #0x888\n"
            "mov x27, #0x999\n"
            "mov x28, sp\n"
            "fmov d8,  x19\n"
            "fmov d9,  x20\n"
            "fmov d10, x21\n"
            "fmov d11, x22\n"
            "fmov d12, x23\n"
            "fmov d13, x24\n"
            "fmov d14, x25\n"
            "fmov d15, x26\n"
            "bl _nano_generate\n"
            "mov x9, #1\n"
            "cmp x19, #0x111\n csel x9, x9, xzr, eq\n"
            "cmp x20, #0x222\n csel x9, x9, xzr, eq\n"
            "cmp x21, #0x333\n csel x9, x9, xzr, eq\n"
            "cmp x22, #0x444\n csel x9, x9, xzr, eq\n"
            "cmp x23, #0x555\n csel x9, x9, xzr, eq\n"
            "cmp x24, #0x666\n csel x9, x9, xzr, eq\n"
            "cmp x25, #0x777\n csel x9, x9, xzr, eq\n"
            "cmp x26, #0x888\n csel x9, x9, xzr, eq\n"
            "cmp x27, #0x999\n csel x9, x9, xzr, eq\n"
            "cmp sp, x28\n     csel x9, x9, xzr, eq\n"
            "fmov x10, d8\n  cmp x10, x19\n csel x9, x9, xzr, eq\n"
            "fmov x10, d9\n  cmp x10, x20\n csel x9, x9, xzr, eq\n"
            "fmov x10, d10\n cmp x10, x21\n csel x9, x9, xzr, eq\n"
            "fmov x10, d11\n cmp x10, x22\n csel x9, x9, xzr, eq\n"
            "fmov x10, d12\n cmp x10, x23\n csel x9, x9, xzr, eq\n"
            "fmov x10, d13\n cmp x10, x24\n csel x9, x9, xzr, eq\n"
            "fmov x10, d14\n cmp x10, x25\n csel x9, x9, xzr, eq\n"
            "fmov x10, d15\n cmp x10, x26\n csel x9, x9, xzr, eq\n"
            "ldp d14, d15, [sp, #128]\n"
            "ldp d12, d13, [sp, #112]\n"
            "ldp d10, d11, [sp, #96]\n"
            "ldp d8,  d9,  [sp, #80]\n"
            "ldp x27, x28, [sp, #64]\n"
            "ldp x25, x26, [sp, #48]\n"
            "ldp x23, x24, [sp, #32]\n"
            "ldp x21, x22, [sp, #16]\n"
            "ldp x19, x20, [sp], #144\n"
            : "+r"(r0), "=r"(r_ok)
            :
            : "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x10", "x11",
              "x12", "x13", "x14", "x15", "x16", "x17", "x30", "v0", "v1",
              "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
        assert(r_ok == 1);
        assert((int)(uint32_t)r0 == (mode == 0 ? 1 : 0));
        assert(env.pool_depth == 0);
        g_env = NULL;
    }
}

static void test_negative_control(void) {
    EventLog a = {.n = 2};
    a.ev[0] = (LogEvent){.kind = EV_TARGET, .a = 0, .b = 12, .d = 48};
    a.ev[1] = (LogEvent){.kind = EV_EMIT, .a = 2, .aux = {100, 2}, .aux_n = 2};
    EventLog b = a;
    assert(compare_logs(&a, &b, "neg_eq", 0) == 1);
    b.ev[0].d = 0; // tile diff
    assert(compare_logs(&a, &b, "neg_tile", 0) == 0);
    b = a;
    b.ev[1].aux[1] = 3; // emitted token diff
    assert(compare_logs(&a, &b, "neg_tok", 0) == 0);
    b = a;
    b.n = 1;
    assert(compare_logs(&a, &b, "neg_len", 0) == 0);
}

int main(void) {
    test_all_scenarios();
    test_abi_preservation();
    test_negative_control();
    printf("nano_generate differential: %llu scenarios passed, 0 mismatches (%llu events, pools balanced)\n",
           (unsigned long long)g_scenarios_passed, (unsigned long long)g_total_events);
    printf("ABI preservation: ok (success + error paths)\n");
    printf("negative control: ok\n");
    return 0;
}
