# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.
# Copyright (C) 2026, BigVision LLC, all rights reserved.
"""Offline calibration of the accel GPU selection heuristic (non_cpu_hal/gpu/heuristic), as README.md describes:
cases and measurement plans for bench.cpp, merging measurement passes, fitting a calibration, deciding which kernels
the heuristic is trusted with, writing profiles.hpp rows, and the regret of the shipped heuristic measured end to end.

  calibrate.py cases <cases.tsv>
  calibrate.py plan <cases.tsv> <dumpdir> <plan.tsv>
  calibrate.py combos <cases.tsv> <dumpdir> <meas.tsv> <plan.tsv>
  calibrate.py merge <out.tsv> <meas.tsv>...
  calibrate.py fit <cases.tsv> <dumpdir> <meas.tsv> <combos.tsv> <cuda|hip> <fit.json>
  calibrate.py trust <cases.tsv> <dumpdir> <meas.tsv> <combos.tsv> <fit.json>
  calibrate.py profiles <arch> <cuda|hip> <fit.json> <trusted kernels> [<arch> ...]
  calibrate.py e2e <cases.tsv> <dumpdir> <meas.tsv> <combos.tsv> <e2e.tsv>
"""
import collections, csv, json, math, os, sys

import numpy as np
from scipy.optimize import least_squares

TRAIN_SIZES = [(640, 480), (1920, 1080), (3840, 2160)]
VALID_SIZES = [(1280, 720), (1000, 750), (2592, 1944)]
BLUR_TYPES = ['8UC1', '8UC3', '8UC4', '16UC1', '32FC1']
COLS = ['kind', 'kernel', 'rows', 'cols', 'type', 'detail', 'spec', 'status', 'predicted_us', 'fpOps', 'intOps',
        'memInstr', 'cacheBytes', 'dramBytes', 'sharedBytes', 'barriers', 'bytesInFlight', 'serialLoads', 'blocks', 'blocksPerUnit',
        'warpsPerBlock', 'activeWarps', 'waves', 'tailEff', 'laneEff', 'unitUtil', 'warpSize', 'busiestBlocks', 'clockHz', 'dramBasis', 'cacheBasis',
        'memInstrBasis', 'sharedBasis', 'fpBasis', 'intBasis', 'cacheBytesBasis', 'workspaceBytes', 'stages', 'variant']


def cases():
    out = []
    for split, sizes, ks in (('t', TRAIN_SIZES, [3, 7, 21]), ('v', VALID_SIZES, [5, 9, 15])):
        for w, h in sizes:
            for t in BLUR_TYPES:
                for k in ks:
                    out.append(('b%s_%dx%d_%s_k%d' % (split, w, h, t, k), 'blur', w, h, t, k))
                for interp in (0, 1):
                    out.append(('w%s_%dx%d_%s_%d' % (split, w, h, t, interp), 'warp', w, h, t, interp))
            for t in ('32FC1', '32FC4'):
                for dim in (0, 1):
                    out.append(('r%s_%dx%d_%s_d%d' % (split, w, h, t, dim), 'reduce', w, h, t, dim))
    return out


def read_cases(path):
    return [l.rstrip('\n').split('\t') for l in open(path) if l.strip()]


def read_dump(path):
    """the unique lines of a dump, launches and plans, as dicts"""
    seen, out = set(), []
    if not os.path.exists(path):
        return out
    for i, r in enumerate(csv.reader(open(path), delimiter='\t')):
        if i == 0 or not r or r[0] == 'kind':
            continue
        d = dict(zip(COLS, r))
        key = (d['kind'], d['kernel'], d['rows'], d['cols'], d['type'], d['detail'], d['spec'])
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def forced(op, kernel, spec):
    """the manual tuning that runs one candidate"""
    if op == 'blur':
        return ('gaussianBlur:algo=tiled;' if kernel == 'blurTiled' else 'gaussianBlur:algo=twopass;') + spec
    return spec


def plan(cases_path, dumpdir, out_path):
    with open(out_path, 'w') as f:
        for c in read_cases(cases_path):
            cid, op = c[0], c[1]
            base = '\t'.join(c)
            f.write('%s\tdefault\t-\n%s\theuristic\t-\n' % (base, base))
            for d in read_dump(os.path.join(dumpdir, cid + '.tsv')):
                if d['kind'] == 'launch' and d['status'] == 'ok':
                    f.write('%s\theuristic\t%s\n' % (base, forced(op, d['kernel'], d['spec'])))


def combos(cases_path, dumpdir, meas_path, out_path, top=3):
    meas = collections.defaultdict(list)
    for r in csv.DictReader(open(meas_path), delimiter='\t'):
        meas[r['id']].append((float(r['median_us']), r['spec']))
    with open(out_path, 'w') as f:
        for c in read_cases(cases_path):
            if c[1] != 'blur':
                continue
            rows = sorted(m for m in meas[c[0]] if ';blurRows:' in m[1])[:top]
            cols = sorted(m for m in meas[c[0]] if ';blurCols:' in m[1])[:top]
            for _, rs in rows:
                for _, cs in cols:
                    f.write('%s\theuristic\t%s;%s\n' % ('\t'.join(c), rs, cs.split(';', 1)[1]))



COEFS = ['dram', 'cache', 'memInstr', 'shared', 'fp', 'integer', 'launchUs', 'barrierCycles', 'blockCycles',
         'workspaceUs', 'latencyCycles', 'cacheMB', 'latencyKB', 'issueWarps', 'tailWeight', 'overlap']
DEFAULTS = {'cuda': [0.8, 0.6, 0.5, 0.6, 0.6, 0.6, 4, 40, 100, 3, 400, 0, 6, 8, 0.5, 4],
            'hip': [0.7, 0.6, 0.5, 0.6, 0.6, 0.6, 6, 40, 100, 3, 500, 0, 6, 8, 0.5, 4]}
BOUNDS = {'dram': (0.02, 4), 'cache': (0.02, 8), 'memInstr': (0.02, 8), 'shared': (0.02, 8), 'fp': (0.02, 8),
          'integer': (0.02, 8), 'launchUs': (0.3, 40), 'barrierCycles': (1, 4000), 'blockCycles': (1, 20000), 'latencyCycles': (200, 4000), 'workspaceUs': (0.01, 200),
          'cacheMB': (0.25, 512), 'latencyKB': (2, 256), 'issueWarps': (4, 64), 'tailWeight': (0.0, 2),
          'overlap': (1, 12)}
OPS = ['blur', 'warp', 'reduce']
F = lambda d, k: float(d[k])


def predict(f, c, factors=None):
    """model.hpp predict() for the dumped features f and coefficients c (a dict), in seconds"""
    aw = F(f, 'activeWarps')
    mem_eff = min(1., aw * F(f, 'warpSize') * F(f, 'bytesInFlight') / (c['latencyKB'] * 1024))
    issue_eff = min(1., aw / c['issueWarps']) * F(f, 'laneEff')
    cache_bytes = c['cacheMB'] * (1 << 20) if c['cacheMB'] > 0 else F(f, 'cacheBytesBasis')
    dram = F(f, 'dramBytes')
    t_dram = dram * min(1., dram / cache_bytes) / (F(f, 'dramBasis') * c['dram'] * mem_eff)
    t_cache = F(f, 'cacheBytes') / (F(f, 'cacheBasis') * c['cache'] * mem_eff)
    t_mem = F(f, 'memInstr') / (F(f, 'memInstrBasis') * c['memInstr'] * issue_eff)
    t_shared = F(f, 'sharedBytes') / (F(f, 'sharedBasis') * c['shared'] * issue_eff)
    t_comp = (F(f, 'fpOps') / (F(f, 'fpBasis') * c['fp']) + F(f, 'intOps') / (F(f, 'intBasis') * c['integer'])) / issue_eff
    p = c['overlap']
    body = sum(x ** p for x in (t_dram, t_cache, t_mem, t_shared, t_comp)) ** (1 / p)
    body *= (1 + c['tailWeight'] * (1 / F(f, 'tailEff') - 1)) / F(f, 'unitUtil')
    body *= c.get('factors', {}).get(f['variant'], 1.)
    chain = F(f, 'serialLoads') * c['latencyCycles'] / F(f, 'clockHz')
    body = (body ** p + chain ** p) ** (1 / p)
    sync = F(f, 'barriers') * F(f, 'waves') * c['barrierCycles'] / F(f, 'clockHz')
    return c['launchUs'] * 1e-6 + body + sync + F(f, 'busiestBlocks') * c['blockCycles'] / F(f, 'clockHz')


class Case:
    def __init__(self, row, dumpdir):
        self.id, self.op = row[0], row[1]
        self.split = 'train' if self.id[1] == 't' else 'valid'
        self.launch = collections.OrderedDict()     # kernel -> [(spec, features)] in priced order, default first
        self.default = {}
        self.stagesH = None                         # the dumped heuristic's two-pass stages
        for d in read_dump(os.path.join(dumpdir, self.id + '.tsv')):
            if d['kind'] == 'launch':
                if d['kernel'] not in self.default:
                    self.default[d['kernel']] = d['spec']
                if d['status'] == 'ok':
                    self.launch.setdefault(d['kernel'], []).append((d['spec'], d))
            elif d['spec'].startswith('gaussianBlur:algo=twopass') and d['status'] == 'ok':
                self.stagesH = d['stages'].split(';')
        self.features = {(k, s): f for k, v in self.launch.items() for s, f in v}
        self.meas = {}

    def lines(self):
        """(stages, workspace, measured seconds) of every measured candidate"""
        out = []
        for spec, t in self.meas.items():
            if spec in ('<default>', '<heuristic>'):
                continue
            if self.op != 'blur':
                kernel = spec.split(':')[0]
                out.append(([(kernel, spec)], False, t))
            elif spec.startswith('gaussianBlur:algo=tiled;'):
                out.append(([('blurTiled', spec.split(';', 1)[1])], False, t))
            else:
                parts = spec.split(';')[1:]
                rows = [p for p in parts if p.startswith('blurRows:')] or [self.stagesH[0]]
                cols = [p for p in parts if p.startswith('blurCols:')] or [self.stagesH[1]]
                out.append(([('blurRows', rows[0]), ('blurCols', cols[0])], True, t))
        return [l for l in out if all(s in self.features for s in l[0])]


def load(cases_path, dumpdir, meas_paths):
    cases = {r[0]: Case(r, dumpdir) for r in read_cases(cases_path)}
    for path in meas_paths:
        for r in csv.DictReader(open(path), delimiter='\t'):
            c = cases[r['id']]
            key = '<default>' if r['policy'] == 'default' else '<heuristic>' if r['spec'] == '-' else r['spec']
            c.meas[key] = float(r['median_us']) * 1e-6
    return cases


def coefs_dict(x, names=COEFS):
    return dict(zip(names, x))


def check(cases, runtime):
    c = coefs_dict(DEFAULTS[runtime])
    worst = 0
    for case in cases.values():
        for kernel, cands in case.launch.items():
            for spec, f in cands:
                worst = max(worst, abs(predict(f, c) * 1e6 - float(f['predicted_us'])) / float(f['predicted_us']))
    return worst


def op_prediction(case, stages, workspace, c, overhead):
    t = sum(predict(case.features[s], c) for s in stages)
    return t + (c['workspaceUs'] * 1e-6 if workspace else 0) + overhead[case.op]


FEATS = ['activeWarps', 'bytesInFlight', 'warpSize', 'laneEff', 'cacheBytesBasis', 'dramBytes', 'dramBasis', 'cacheBytes',
         'cacheBasis', 'memInstr', 'memInstrBasis', 'sharedBytes', 'sharedBasis', 'fpOps', 'fpBasis', 'intOps',
         'intBasis', 'tailEff', 'barriers', 'waves', 'clockHz', 'unitUtil', 'busiestBlocks', 'serialLoads']


def predict_vec(X, c, factor=1.):
    """predict() over the rows of X (columns FEATS), each body scaled by its variant's factor"""
    g = {n: X[:, i] for i, n in enumerate(FEATS)}
    mem_eff = np.minimum(1., g['activeWarps'] * g['warpSize'] * g['bytesInFlight'] / (c['latencyKB'] * 1024))
    issue_eff = np.minimum(1., g['activeWarps'] / c['issueWarps']) * g['laneEff']
    cache_bytes = c['cacheMB'] * (1 << 20) if c['cacheMB'] > 0 else g['cacheBytesBasis']
    dram = g['dramBytes']
    parts = [dram * np.minimum(1., dram / cache_bytes) / (g['dramBasis'] * c['dram'] * mem_eff),
             g['cacheBytes'] / (g['cacheBasis'] * c['cache'] * mem_eff),
             g['memInstr'] / (g['memInstrBasis'] * c['memInstr'] * issue_eff),
             g['sharedBytes'] / (g['sharedBasis'] * c['shared'] * issue_eff),
             (g['fpOps'] / (g['fpBasis'] * c['fp']) + g['intOps'] / (g['intBasis'] * c['integer'])) / issue_eff]
    p = c['overlap']
    body = sum(x ** p for x in parts) ** (1 / p) * (1 + c['tailWeight'] * (1 / g['tailEff'] - 1)) / g['unitUtil'] * factor
    chain = g['serialLoads'] * c['latencyCycles'] / g['clockHz']
    body = (body ** p + chain ** p) ** (1 / p)
    return (c['launchUs'] * 1e-6 + body + g['barriers'] * g['waves'] * c['barrierCycles'] / g['clockHz'] +
            g['busiestBlocks'] * c['blockCycles'] / g['clockHz'])


class Table:
    """every priced candidate of every case as one feature matrix, and the measured lines as indices into it"""
    def __init__(self, cases, split=None):
        self.index, rows, self.variants = {}, [], []
        for case in cases.values():
            for kernel, cands in case.launch.items():
                for spec, f in cands:
                    self.index[(case.id, kernel, spec)] = len(rows)
                    rows.append([float(f[n]) for n in FEATS])
                    self.variants.append(f['variant'])
        self.X = np.array(rows)
        a, b, ws, op, t, w = [], [], [], [], [], []
        for case in cases.values():
            if split and case.split != split:
                continue
            lines = case.lines()
            for st, wsp, tm in lines:
                a.append(self.index[(case.id,) + st[0]])
                b.append(self.index[(case.id,) + st[1]] if len(st) > 1 else -1)
                ws.append(1. if wsp else 0.)
                op.append(OPS.index(case.op))
                t.append(tm)
                w.append(1 / math.sqrt(len(lines)))
        self.a, self.b, self.ws, self.op = np.array(a), np.array(b), np.array(ws), np.array(op)
        self.t, self.w = np.array(t), np.array(w)

    def factor_vec(self, factors):
        return np.array([factors.get(v, 1.) for v in self.variants])

    def predicted_lines(self, c, overhead):
        u = predict_vec(self.X, c, self.factor_vec(c.get('factors', {})))
        two = np.where(self.b >= 0, u[np.maximum(self.b, 0)], 0.)
        return u[self.a] + two + self.ws * c['workspaceUs'] * 1e-6 + np.array([overhead[o] for o in OPS])[self.op]


def fit(cases, runtime, starts=6, variant_factors=True):
    table = Table(cases, 'train')
    used = sorted(set(table.variants[i] for i in np.concatenate([table.a, table.b[table.b >= 0]])))
    variants = used if variant_factors else []
    nc, no = len(COEFS), len(OPS)
    lo = np.log([BOUNDS[n][0] for n in COEFS] + [1e-7] * no + [0.2] * len(variants))
    hi = np.log([BOUNDS[n][1] for n in COEFS] + [3e-4] * no + [5.] * len(variants))
    x0 = np.log([max(min(v, BOUNDS[n][1]), BOUNDS[n][0]) if n != 'cacheMB' else 16
                 for n, v in zip(COEFS, DEFAULTS[runtime])] + [1e-5] * no + [1.] * len(variants))
    x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)

    def unpack(v):
        c = coefs_dict(v[:nc])
        c['factors'] = dict(zip(variants, v[nc + no:]))
        return c, dict(zip(OPS, v[nc:nc + no]))

    def residuals(lx):
        c, overhead = unpack(np.exp(lx))
        return np.log(table.predicted_lines(c, overhead) / table.t) * table.w

    best = None
    for start in range(starts):
        xs = x0 if start == 0 else np.clip(x0 + np.random.RandomState(start).normal(0, 0.7, x0.shape), lo + 1e-9,
                                                                                     hi - 1e-9)
        res = least_squares(residuals, xs, bounds=(lo, hi), x_scale=1.0, max_nfev=2000)
        if best is None or res.cost < best.cost:
            best = res
    return unpack(np.exp(best.x))


def algo_of(spec):
    for p in spec.split(':', 1)[1].split(','):
        if p.startswith('algo='):
            return p[5:]
    return None


def select_launch(case, kernel, c, margin=0.02, exact=True):
    """model.hpp's choice for one kernel: the default first, another must be predicted faster by the margin"""
    cands = case.launch.get(kernel, [])
    default = case.default.get(kernel)
    best, bar = None, float('inf')
    for spec, f in cands:
        if exact and algo_of(default) is not None and algo_of(spec) != algo_of(default):
            continue
        t = predict(f, c)
        if spec == default:
            best, bar, chosen_t = spec, t * (1 - margin), t
            break
    for spec, f in cands:
        if spec == default or (exact and algo_of(default) is not None and algo_of(spec) != algo_of(default)):
            continue
        t = predict(f, c)
        if t < bar:
            best, bar, chosen_t = spec, t, t
    return best, chosen_t


def select(case, c, margin=0.02):
    """the chosen stages of a case: the algorithm for blur (tiled is the default), else the kernel's choice"""
    if case.op != 'blur':
        kernel = next(iter(case.launch))
        return [(kernel, select_launch(case, kernel, c)[0])]
    tiled, tt = select_launch(case, 'blurTiled', c)
    rows, tr = select_launch(case, 'blurRows', c)
    cols, tc = select_launch(case, 'blurCols', c)
    two = tr + tc + c['workspaceUs'] * 1e-6
    if tiled is not None and tt * (1 - margin) <= two:
        return [('blurTiled', tiled)]
    return [('blurRows', rows), ('blurCols', cols)]


def measured(case, stages):
    """the measured time of a choice, two-pass combinations added up from the measured passes when not measured"""
    if len(stages) == 1:
        spec = stages[0][1]
        return case.meas.get('gaussianBlur:algo=tiled;' + spec if case.op == 'blur' else spec)
    r, cl = stages[0][1], stages[1][1]
    both = case.meas.get('gaussianBlur:algo=twopass;%s;%s' % (r, cl))
    if both:
        return both
    with_r = case.meas.get('gaussianBlur:algo=twopass;' + r)
    with_c = case.meas.get('gaussianBlur:algo=twopass;' + cl)
    if r == case.stagesH[0]:
        return with_c
    if cl == case.stagesH[1]:
        return with_r
    base = case.meas.get('gaussianBlur:algo=twopass;' + case.stagesH[0])
    return with_r + with_c - base if with_r and with_c and base else None


def oracle(case, exact=True):
    best = min(case.meas.values())
    if exact and case.op == 'reduce':
        kernel = next(iter(case.launch))
        default = case.default[kernel]
        best = min(t for s, t in case.meas.items() if s.startswith(kernel) and algo_of(s) == algo_of(default))
    return best


def stats(xs):
    xs = sorted(xs)
    if not xs:
        return 'n=0'
    q = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    return 'n=%3d median %5.1f%%  p95 %5.1f%%  max %6.1f%%  mean %5.1f%%' % (
        len(xs), 100 * q(0.5), 100 * q(0.95), 100 * xs[-1], 100 * sum(xs) / len(xs))


def report(cases, c, label):
    print('==', label)
    for split in ('train', 'valid'):
        for op in OPS + ['all']:
            sel = [k for k in cases.values() if k.split == split and (op == 'all' or k.op == op)]
            regret_d, regret_h, regret_c = [], [], []
            for k in sel:
                o = oracle(k)
                regret_d.append(k.meas['<default>'] / o - 1)
                regret_h.append(k.meas['<heuristic>'] / o - 1)
                m = measured(k, select(k, c)) if c else None
                if m:
                    regret_c.append(m / o - 1)
            print('  %-5s %-6s default   %s' % (split, op, stats(regret_d)))
            print('  %-5s %-6s heuristic %s' % (split, op, stats(regret_h)))
            if c:
                print('  %-5s %-6s fitted    %s' % (split, op, stats(regret_c)))



def merge(out_path, paths):
    """per (id, policy, spec), the measurement pass with the lowest median"""
    best, order = {}, []
    for path in paths:
        for r in csv.DictReader(open(path), delimiter='\t'):
            k = (r['id'], r['policy'], r['spec'])
            if k not in best:
                order.append(k)
            if k not in best or float(r['median_us']) < float(best[k]['median_us']):
                best[k] = r
    with open(out_path, 'w') as f:
        f.write('id\tpolicy\tspec\tmedian_us\tmin_us\tondevice\n')
        for k in order:
            r = best[k]
            f.write('\t'.join([r['id'], r['policy'], r['spec'], r['median_us'], r['min_us'], r['ondevice']]) + '\n')


def quantile(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]


def trust(cases, c):
    """the operations whose held-out regret under the fitted heuristic is no worse than the defaults', median and p95"""
    trusted = []
    for op in OPS:
        val = [k for k in cases.values() if k.split == 'valid' and k.op == op]
        d = [k.meas['<default>'] / oracle(k) - 1 for k in val]
        f = [measured(k, select(k, c)) / oracle(k) - 1 for k in val]
        ok = quantile(f, .5) <= quantile(d, .5) and quantile(f, .95) <= quantile(d, .95)
        trusted += [op] if ok else []
        print('%-7s default median %5.1f%% p95 %5.1f%% | fitted median %5.1f%% p95 %5.1f%% -> %s' % (
            op, 100 * quantile(d, .5), 100 * quantile(d, .95), 100 * quantile(f, .5), 100 * quantile(f, .95),
            'trusted' if ok else 'default kept'))
    return trusted


def profiles(args):
    """the CALIBRATIONS and VARIANT_CALIBRATIONS rows of fitted architectures"""
    rows, variants = [], []
    for i in range(0, len(args), 4):
        arch, runtime, path, trusted = args[i:i + 4]
        c = dict(json.load(open(path))['coefficients'])
        # body * factor is unchanged when the throughput shares and the factors are divided by the same scale, so the
        # factors are normalized to a geometric mean of 1 and the shares carry the scale
        factors = c.get('factors', {})
        scale = math.exp(sum(math.log(v) for v in factors.values()) / len(factors)) if factors else 1.
        for n in ('dram', 'cache', 'memInstr', 'shared', 'fp', 'integer'):
            c[n] /= scale
        rows.append((runtime, '    { "%s",\n      %s,\n      "%s" },' % (arch, ', '.join('%.4g' % c[n] for n in COEFS),
                                                                         trusted)))
        for key, v in sorted(factors.items()):
            variants.append((runtime, '    { "%s", "%s", %.3f },' % (arch, key, v / scale)))
    for name, items in (('CALIBRATIONS', rows), ('VARIANT_CALIBRATIONS', variants)):
        print('//', name)
        print('#ifdef CV_ACCEL_GPU_HIP')
        print('\n'.join(line for rt, line in items if rt == 'hip'))
        print('#else')
        print('\n'.join(line for rt, line in items if rt == 'cuda'))
        print('#endif')


def e2e(cases, path):
    """the measured regret of the policies of an e2e measurement and their speedup over the default"""
    e = collections.defaultdict(dict)
    for r in csv.DictReader(open(path), delimiter='\t'):
        e[r['id']][r['policy']] = float(r['median_us']) * 1e-6
    policies = sorted(set(p for v in e.values() for p in v))
    for split in ('train', 'valid'):
        for op in OPS + ['all']:
            sel = [k for k in cases.values() if k.split == split and (op == 'all' or k.op == op)]
            for pol in policies:
                reg, sp = [], []
                for k in sel:
                    o = min([oracle(k)] + list(e[k.id].values()))
                    reg.append(e[k.id][pol] / o - 1)
                    sp.append(math.log(e[k.id]['default'] / e[k.id][pol]))
                print('%-6s %-7s %-22s regret median %5.1f%% p95 %5.1f%% max %6.1f%%  speedup over default %.3fx' % (
                    split, op, pol, 100 * quantile(reg, .5), 100 * quantile(reg, .95), 100 * max(reg),
                    math.exp(sum(sp) / len(sp))))


if __name__ == '__main__':
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == 'cases':
        with open(a[0], 'w') as f:
            for c in cases():
                f.write('\t'.join(map(str, c)) + '\n')
    elif cmd == 'plan':
        plan(*a[:3])
    elif cmd == 'combos':
        combos(*a[:4])
    elif cmd == 'merge':
        merge(a[0], a[1:])
    elif cmd == 'profiles':
        profiles(a)
    else:
        db = load(a[0], a[1], [a[2], a[3]])
        if cmd == 'fit':
            print('model copy vs C++ predictions: worst relative difference %.2e' % check(db, a[4]))
            report(db, None, 'measured: the default and the dumped heuristic vs the fastest measured')
            c, overhead = fit(db, a[4])
            print('fitted:', ', '.join('%s=%.4g' % (k, v) for k, v in c.items() if k != 'factors'),
                  '| overhead us:', ', '.join('%s=%.1f' % (k, v * 1e6) for k, v in overhead.items()))
            report(db, c, 'emulated: the fitted heuristic vs the fastest measured')
            json.dump({'coefficients': c, 'overhead': overhead}, open(a[5], 'w'), indent=1)
        elif cmd == 'trust':
            trust(db, json.load(open(a[4]))['coefficients'])
        elif cmd == 'e2e':
            e2e(db, a[4])
