"""Exact set cover: packed fixed-point PDHG dual bound + decision search.

For every instance we first drop dominated subsets, then run a short
primal-dual hybrid gradient iteration on the covering LP relaxation.
Both matrix products of that iteration are evaluated for all rows at
once by packing one 16-bit field per subset (or per element) into a
single big integer.  The averaged dual iterate is rescaled to integer
weights, polished into a maximal feasible dual solution, and those
weights drive both a greedy upper bound and a branch-and-bound
decision search (can K subsets cover?) with SWAR feasibility tests.
"""

import os
import struct
import sys

SCALE = 8192
STEP = 0.9

POW2 = [1 << i for i in range(64)]
FIELD = [1 << (16 * j) for j in range(64)]
SIGN = [0x8000 << (16 * j) for j in range(64)]
ONES = [sum(1 << (16 * j) for j in range(n)) for n in range(65)]
SIGNALL = [sum(SIGN[:n]) for n in range(65)]
FMT_H = ["<%dH" % n for n in range(65)]


def _greedy(masks, elem_sets, values, dec):
    """Greedy cover count; values[j] is the current marginal score."""
    n = len(masks)
    uncovered = 0
    for m in masks:
        uncovered |= m
    cover = []
    get = values.__getitem__
    while uncovered:
        j = max(range(n), key=get)
        newly = masks[j] & uncovered
        if not newly:
            break
        uncovered ^= newly
        cover.append(j)
        while newly:
            lsb = newly & -newly
            e = lsb.bit_length() - 1
            newly ^= lsb
            d = dec[e]
            for s in elem_sets[e]:
                values[s] -= d
        values[j] = -1 << 40
    # Drop sets made redundant by later picks.
    counts = [0] * 64
    for j in cover:
        rest = masks[j]
        while rest:
            lsb = rest & -rest
            counts[lsb.bit_length() - 1] += 1
            rest ^= lsb
    kept = 0
    for j in reversed(cover):
        rest = masks[j]
        redundant = True
        while rest:
            lsb = rest & -rest
            if counts[lsb.bit_length() - 1] < 2:
                redundant = False
                break
            rest ^= lsb
        if redundant:
            rest = masks[j]
            while rest:
                lsb = rest & -rest
                counts[lsb.bit_length() - 1] -= 1
                rest ^= lsb
        else:
            kept += 1
    return kept


def solve_case(universe, masks_in):
    U = universe
    if U <= 0:
        return 0
    full = (1 << U) - 1
    masks = []
    seen = set()
    union = 0
    for m in masks_in:
        m &= full
        if m and m not in seen:
            seen.add(m)
            masks.append(m)
            union |= m
    if union != full:
        return -1
    if full in seen:
        return 1

    # Drop dominated subsets (a subset of another subset), largest first.
    masks.sort(key=int.bit_count, reverse=True)
    kept = []
    kept_sz = []
    for m in masks:
        sz = m.bit_count()
        dominated = False
        for k, ksz in zip(kept, kept_sz):
            if ksz == sz:
                break
            if m | k == k:
                dominated = True
                break
        if not dominated:
            kept.append(m)
            kept_sz.append(sz)
    masks = kept
    sizes = kept_sz
    n = len(masks)
    max_size = sizes[0]

    # Incidence structures plus packed indicator rows for both products.
    elem_sets = [[] for _ in range(U)]
    ind_sub = [0] * U          # per element: 16-bit field per subset
    ind_elem = []              # per subset: 16-bit field per element
    for j, m in enumerate(masks):
        field = FIELD[j]
        row = 0
        rest = m
        while rest:
            lsb = rest & -rest
            e = lsb.bit_length() - 1
            rest ^= lsb
            elem_sets[e].append(j)
            ind_sub[e] += field
            row |= FIELD[e]
        ind_elem.append(row)
    degrees = [len(s) for s in elem_sets]
    max_deg = max(degrees)

    # ---- Packed fixed-point PDHG on the LP relaxation ----
    if max_deg <= 21:
        Q = 1024
    elif max_deg <= 42:
        Q = 512
    else:
        Q = 256
    if U < 20:
        iters = 16
    elif U < 30:
        iters = 18
    else:
        iters = 20
    tau = [STEP / sz for sz in sizes]
    sigma = [STEP / d for d in degrees]
    target = [(d + 1) * Q for d in degrees]
    fmt_n = FMT_H[n]
    fmt_u = FMT_H[U]
    unpack = struct.unpack
    x = [0] * n
    p = [0] * U
    avg_packed = 0
    avg_count = 0
    half = iters // 2
    for it in range(iters):
        load_acc = 0
        for pe, row in zip(p, ind_sub):
            if pe:
                load_acc += pe * row
        loads = unpack(fmt_n, load_acc.to_bytes(2 * n, "little"))
        x_new = [
            Q if (v := xj + t * (ld - Q)) > Q else 0 if v < 0 else int(v + 0.5)
            for xj, t, ld in zip(x, tau, loads)
        ]
        cov_acc = 0
        for xn, xo, row in zip(x_new, x, ind_elem):
            xb = 2 * xn - xo + Q
            if xb:
                cov_acc += xb * row
        covs = unpack(fmt_u, cov_acc.to_bytes(2 * U, "little"))
        p = [
            Q if (v := pe + s * (tg - cv)) > Q else 0 if v < 0 else int(v + 0.5)
            for pe, s, tg, cv in zip(p, sigma, target, covs)
        ]
        x = x_new
        if it >= half:
            avg_packed += int.from_bytes(struct.pack(fmt_u, *p), "little")
            avg_count += 1

    # Rescale averaged duals to integer weights with subset load <= SCALE.
    avg_fields = unpack(fmt_u, avg_packed.to_bytes(2 * U, "little"))
    denom = avg_count * Q
    w = [a * SCALE // denom for a in avg_fields]

    def subset_loads(weights):
        # Split weights into high/low bytes so packed fields stay
        # inside 16 bits, then recombine the two field vectors.
        hi_acc = 0
        lo_acc = 0
        for we, row in zip(weights, ind_sub):
            if we:
                hi_acc += (we >> 8) * row
                lo_acc += (we & 255) * row
        hi = unpack(fmt_n, hi_acc.to_bytes(2 * n, "little"))
        lo = unpack(fmt_n, lo_acc.to_bytes(2 * n, "little"))
        return [(h << 8) + l for h, l in zip(hi, lo)]

    loads = subset_loads(w)
    max_load = max(loads)
    if max_load > SCALE:
        w = [we * SCALE // max_load for we in w]
        loads = subset_loads(w)
    slack = [SCALE - ld for ld in loads]

    # Polish: raise each weight by the least slack of a subset holding
    # it, least-constrained (highest degree) elements last.
    order = sorted(range(U), key=degrees.__getitem__)
    for e in order:
        holders = elem_sets[e]
        delta = min(map(slack.__getitem__, holders))
        if delta:
            w[e] += delta
            for j in holders:
                slack[j] -= delta
    total_w = sum(w)
    lower = (total_w + SCALE - 1) // SCALE
    trivial = (U + max_size - 1) // max_size
    if trivial > lower:
        lower = trivial

    # Greedy upper bounds: dual-weight marginals, then plain sizes.
    gains = [SCALE - s for s in slack]
    dec_w = [we * 64 + 1 for we in w]
    upper = _greedy(masks, elem_sets, [g * 64 + sz for g, sz in zip(gains, sizes)], dec_w)
    if upper > lower:
        size_upper = _greedy(masks, elem_sets, list(sizes), [1] * U)
        if size_upper < upper:
            upper = size_upper
    if upper > lower:
        # Third cheap variant: elements held by few subsets count
        # quadratically more, which often finds a tighter cover.
        score = [SCALE // (d * d) for d in degrees]
        sloads = subset_loads(score)
        s_upper = _greedy(
            masks, elem_sets,
            [g * 64 + sz for g, sz in zip(sloads, sizes)],
            [r * 64 + 1 for r in score],
        )
        if s_upper < upper:
            upper = s_upper
    if lower >= upper:
        return upper

    # ---- Relabel elements, most constrained (lowest degree) first ----
    pos = [0] * U
    for i, e in enumerate(order):
        pos[e] = i
    new_masks = []
    for m in masks:
        nm = 0
        rest = m
        while rest:
            lsb = rest & -rest
            nm |= 1 << pos[lsb.bit_length() - 1]
            rest ^= lsb
        new_masks.append(nm)
    masks = new_masks
    w = [w[e] for e in order]
    elem_sets = [elem_sets[e] for e in order]
    ind_sub = [ind_sub[e] for e in order]
    ind_sign = [row << 15 for row in ind_sub]
    w_ind = [we * row for we, row in zip(w, ind_sub)]
    gains_packed = int.from_bytes(struct.pack(fmt_n, *gains), "little")
    avail_all = SIGNALL[n]
    ones = ONES[n]
    memo = {}

    def search(uncovered, avail, gains_pk, rem, dual_left,
               masks=masks, elem_sets=elem_sets, ind_sign=ind_sign,
               w=w, w_ind=w_ind, memo=memo, max_size=max_size,
               avail_all=avail_all, ones=ones, SIGN=SIGN, SCALE=SCALE):
        while True:
            if not uncovered:
                return True
            if rem == 0 or dual_left > rem * SCALE:
                return False
            if uncovered.bit_count() > rem * max_size:
                return False
            key = (uncovered, avail)
            failed = memo.get(key)
            if failed is not None and failed >= rem:
                return False
            if rem == 1:
                e = (uncovered & -uncovered).bit_length() - 1
                for j in elem_sets[e]:
                    if avail & SIGN[j] and masks[j] & uncovered == uncovered:
                        return True
                memo[key] = rem
                return False

            # Feasible subsets: gain at least dual_left-(rem-1)*SCALE,
            # tested for every subset at once with SWAR sign bits.
            need = dual_left - (rem - 1) * SCALE
            if need > 0:
                feas_sign = (gains_pk + avail_all - need * ones) & avail
            else:
                feas_sign = avail
            # Pivot: uncovered element with fewest feasible holders,
            # ties broken by larger dual weight.
            pivot = -1
            pivot_deg = 1 << 30
            pivot_w = -1
            rest = uncovered
            while rest:
                lsb = rest & -rest
                e = lsb.bit_length() - 1
                rest ^= lsb
                d = (feas_sign & ind_sign[e]).bit_count()
                if d < pivot_deg or (d == pivot_deg and w[e] > pivot_w):
                    pivot = e
                    pivot_deg = d
                    pivot_w = w[e]
                    if d <= 1:
                        break
            if pivot_deg == 0:
                memo[key] = rem
                return False

            choices = []
            for j in elem_sets[pivot]:
                if feas_sign & SIGN[j]:
                    gain = (gains_pk >> (16 * j)) & 0xFFFF
                    choices.append((-gain, j))
            choices.sort()

            if pivot_deg == 1:
                j = choices[0][1]
                newly = masks[j] & uncovered
                dual_left += choices[0][0]
                uncovered ^= newly
                avail &= ~SIGN[j]
                rem -= 1
                rest = newly
                while rest:
                    lsb = rest & -rest
                    e = lsb.bit_length() - 1
                    rest ^= lsb
                    if w[e]:
                        gains_pk -= w_ind[e]
                continue

            if rem == 2:
                excluded = 0
                for neg_gain, j in choices:
                    rest_mask = uncovered & ~masks[j]
                    if not rest_mask:
                        return True
                    e = (rest_mask & -rest_mask).bit_length() - 1
                    for s in elem_sets[e]:
                        if (
                            s != j
                            and not (excluded >> s) & 1
                            and avail & SIGN[s]
                            and masks[s] & rest_mask == rest_mask
                        ):
                            return True
                    excluded |= 1 << j
                memo[key] = rem
                return False

            excluded_sign = 0
            kept_covered = []
            for neg_gain, j in choices:
                covered = masks[j] & uncovered
                dominated = False
                for kc in kept_covered:
                    if covered | kc == kc:
                        dominated = True
                        break
                if dominated:
                    excluded_sign |= SIGN[j]
                    continue
                kept_covered.append(covered)
                branch_gains = gains_pk
                rest = covered
                while rest:
                    lsb = rest & -rest
                    e = lsb.bit_length() - 1
                    rest ^= lsb
                    if w[e]:
                        branch_gains -= w_ind[e]
                if search(
                    uncovered ^ covered,
                    avail & ~SIGN[j] & ~excluded_sign,
                    branch_gains,
                    rem - 1,
                    dual_left + neg_gain,
                ):
                    return True
                excluded_sign |= SIGN[j]
            memo[key] = rem
            return False

    for k in range(lower, upper):
        if search(full, avail_all, gains_packed, k, total_w):
            return k
    return upper


def _solve_bytes(data):
    tokens = list(map(int, data.split()))
    if not tokens:
        return b""
    t = tokens[0]
    p = 1
    get = POW2.__getitem__
    answers = []
    for _ in range(t):
        universe = tokens[p]
        m = tokens[p + 1]
        p += 2
        masks = []
        seen = set()
        for _ in range(m):
            k = tokens[p]
            p += 1
            if k:
                mask = sum(map(get, tokens[p:p + k]))
                p += k
                if mask not in seen:
                    seen.add(mask)
                    masks.append(mask)
        answers.append(str(solve_case(universe, masks)))
    return ("\n".join(answers) + "\n").encode()


def main():
    if os.path.isdir("/input"):
        for name in os.listdir("/input"):
            if name.endswith(".in"):
                with open(os.path.join("/input", name), "rb") as fh:
                    data = fh.read()
                os.makedirs("/output", exist_ok=True)
                out_name = name[:-3] + ".out"
                with open(os.path.join("/output", out_name), "wb") as fh:
                    fh.write(_solve_bytes(data))
                return
    sys.stdout.buffer.write(_solve_bytes(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
