import os
import sys

# Peer/unit tables depend only on the grid size, so build each size once
# and reuse it for every puzzle in the file.
_tables = {}


def tables(n):
    t = _tables.get(n)
    if t is None:
        m = n * n
        peers = []
        for i in range(m):
            r, c = divmod(i, n)
            peers.append(tuple(
                [r * n + cc for cc in range(n) if cc != c] +
                [rr * n + c for rr in range(n) if rr != r]))
        units = [tuple(r * n + c for c in range(n)) for r in range(n)]
        units += [tuple(r * n + c for r in range(n)) for c in range(n)]
        row_unit = [i // n for i in range(m)]
        col_unit = [n + i % n for i in range(m)]
        t = (tuple(peers), tuple(units), row_unit, col_unit)
        _tables[n] = t
    return t


def solve(n, givens, ineqs):
    m = n * n
    full = (1 << n) - 1
    peers, units, row_unit, col_unit = tables(n)
    given_count = sum(1 for g in givens if g)
    # Sparse large grids search deep enough that rescanning every row
    # and column for hidden singles after each guess dominates; there
    # only units containing a changed cell are rescanned. Dense or
    # small grids finish shallow, where the bookkeeping would cost
    # more than the full scan it saves.
    dirty_mode = n >= 7 and given_count * 3 <= m
    # Naked pairs pay off only on near-empty 8x8 grids, where the
    # extra unit scan is repaid by the search nodes it prunes; on
    # denser grids the scan costs more than it saves.
    naked_pairs = n >= 8 and given_count <= 8

    # bigger[a]: cells that must exceed a; smaller[a]: cells below a
    bigger = [[] for _ in range(m)]
    smaller = [[] for _ in range(m)]
    degree = [0] * m
    for a, b in ineqs:
        bigger[a].append(b)
        smaller[b].append(a)
        degree[a] += 1
        degree[b] += 1
    max_degree = max(degree)

    def propagate(mask, queue, root=False):
        inq = bytearray(m)
        for cell in queue:
            inq[cell] = 1
        dirty = bytearray(2 * n)
        dirty_list = []
        if dirty_mode:
            if root:
                dirty_list = list(range(2 * n))
                for u in dirty_list:
                    dirty[u] = 1
            else:
                # The parent mask is already a hidden-single fixpoint,
                # so only the guessed cell's units can gain one first;
                # later changes mark their own units as they happen.
                for cell in queue:
                    for u in (row_unit[cell], col_unit[cell]):
                        if not dirty[u]:
                            dirty[u] = 1
                            dirty_list.append(u)
        head = 0
        while True:
            while head < len(queue):
                a = queue[head]
                head += 1
                inq[a] = 0
                ma = mask[a]
                if ma == 0:
                    return False
                if ma & (ma - 1) == 0:
                    for p in peers[a]:
                        mp = mask[p]
                        if mp & ma:
                            mp &= ~ma
                            if mp == 0:
                                return False
                            mask[p] = mp
                            if dirty_mode:
                                for u in (row_unit[p], col_unit[p]):
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dirty_list.append(u)
                            if not inq[p]:
                                inq[p] = 1
                                queue.append(p)
                # A bigger cell must exceed a's smallest possible
                # value; a smaller cell must stay below a's largest.
                ba = bigger[a]
                if ba:
                    keep = full ^ (((ma & -ma) << 1) - 1)
                    for b in ba:
                        mb = mask[b]
                        nb = mb & keep
                        if nb != mb:
                            if nb == 0:
                                return False
                            mask[b] = nb
                            if dirty_mode:
                                for u in (row_unit[b], col_unit[b]):
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dirty_list.append(u)
                            if not inq[b]:
                                inq[b] = 1
                                queue.append(b)
                sa = smaller[a]
                if sa:
                    keep = (1 << (ma.bit_length() - 1)) - 1
                    for b in sa:
                        mb = mask[b]
                        nb = mb & keep
                        if nb != mb:
                            if nb == 0:
                                return False
                            mask[b] = nb
                            if dirty_mode:
                                for u in (row_unit[b], col_unit[b]):
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dirty_list.append(u)
                            if not inq[b]:
                                inq[b] = 1
                                queue.append(b)
            if dirty_mode:
                if not dirty_list:
                    return True
                scan = dirty_list
                dirty_list = []
                for u in scan:
                    dirty[u] = 0
                scan_units = [units[u] for u in scan]
            else:
                scan_units = units
            placed = False
            for unit in scan_units:
                once = 0
                twice = 0
                for cell in unit:
                    mc = mask[cell]
                    twice |= once & mc
                    once |= mc
                if once != full:
                    return False
                singles = once & ~twice
                if naked_pairs:
                    seen_pair = {}
                    pair_masks = []
                    for cell in unit:
                        mc = mask[cell]
                        if mc.bit_count() == 2:
                            if mc in seen_pair:
                                if mc not in pair_masks:
                                    pair_masks.append(mc)
                                elif seen_pair[mc] > 1:
                                    return False
                                seen_pair[mc] += 1
                            else:
                                seen_pair[mc] = 1
                    for pm in pair_masks:
                        for cell in unit:
                            mc = mask[cell]
                            if mc != pm and mc & pm:
                                nm = mc & ~pm
                                if nm == 0:
                                    return False
                                mask[cell] = nm
                                placed = True
                                for u in (row_unit[cell],
                                          col_unit[cell]):
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dirty_list.append(u)
                                if not inq[cell]:
                                    inq[cell] = 1
                                    queue.append(cell)
                if not singles:
                    continue
                # One pass over the unit: a hidden-single bit sits in
                # exactly one cell, so intersect instead of rescanning
                # the unit once per single value.
                for cell in unit:
                    mc = mask[cell]
                    inter = mc & singles
                    if inter:
                        if inter & (inter - 1):
                            return False
                        if mc != inter:
                            mask[cell] = inter
                            placed = True
                            if dirty_mode:
                                for u in (row_unit[cell],
                                          col_unit[cell]):
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dirty_list.append(u)
                            if not inq[cell]:
                                inq[cell] = 1
                                queue.append(cell)
            if not dirty_mode and not placed:
                return True
            if dirty_mode and head >= len(queue) and not dirty_list:
                return True

    def search(mask):
        # Branch on the undecided cell with fewest candidates (MRV),
        # ties broken toward the cell in the most inequalities.
        best = -1
        best_cnt = n + 1
        best_deg = -1
        for i in range(m):
            cnt = mask[i].bit_count()
            if 1 < cnt < best_cnt or (cnt == best_cnt and cnt > 1
                                      and degree[i] > best_deg):
                best_cnt = cnt
                best_deg = degree[i]
                best = i
                if cnt == 2 and best_deg == max_degree:
                    break
        if best < 0:
            return mask
        cand = mask[best]
        while cand:
            bit = cand & -cand
            cand ^= bit
            nxt = mask[:]
            nxt[best] = bit
            if propagate(nxt, [best]):
                got = search(nxt)
                if got is not None:
                    return got
        return None

    mask = [full] * m
    queue = []
    seen = bytearray(m)
    for i, g in enumerate(givens):
        if g:
            mask[i] = 1 << (g - 1)
            if not seen[i]:
                seen[i] = 1
                queue.append(i)
    # Only givens and inequality endpoints can change anything at the
    # root; every other cell starts full with no constraints to apply.
    for a, b in ineqs:
        for x in (a, b):
            if not seen[x]:
                seen[x] = 1
                queue.append(x)
    if not propagate(mask, queue, root=True):
        return None
    return search(mask)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    data = None
    out_path = None
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        out_path = os.path.join(out_dir, name[:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()

    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    chunks = []
    for _ in range(t):
        n = nums[pos]
        k = nums[pos + 1]
        pos += 2
        m = n * n
        givens = nums[pos:pos + m]
        pos += m
        ineqs = []
        for _ in range(k):
            r1, c1, r2, c2 = nums[pos:pos + 4]
            pos += 4
            ineqs.append((r1 * n + c1, r2 * n + c2))
        mask = solve(n, givens, ineqs)
        rows = []
        for r in range(n):
            base = r * n
            rows.append(" ".join(str(mask[base + c].bit_length())
                                 for c in range(n)))
        chunks.append("\n".join(rows))
    text = "\n".join(chunks) + "\n"
    if out_path is not None:
        with open(out_path, "w") as fh:
            fh.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
