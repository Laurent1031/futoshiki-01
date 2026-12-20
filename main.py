import os
import sys

# Candidate sets are bitmasks over values 1..N (N <= 8), so every mask
# fits in one byte and the hot operations become table lookups:
# population count, the values strictly above a mask's lowest bit
# (what a larger neighbour may still take) and below its highest bit
# (what a smaller neighbour may still take).
POP = tuple(bin(i).count("1") for i in range(256))
ABOVE = tuple((~(((i & -i) << 1) - 1)) & 255 if i else 0 for i in range(256))
BELOW = tuple((1 << (i.bit_length() - 1)) - 1 if i else 0 for i in range(256))
# Weight of an undecided peer by its candidate count, for branching.
PEER_W = (0.0, 0.0, 1.0, 0.5, 1 / 3, 0.25, 0.2, 1 / 6, 1 / 7)

# Peer/unit layouts depend only on the grid size; build each once.
_layouts = {}


def layout(n):
    got = _layouts.get(n)
    if got is None:
        peers = []
        for i in range(n * n):
            r, c = divmod(i, n)
            peers.append(tuple(
                [r * n + x for x in range(n) if x != c] +
                [x * n + c for x in range(n) if x != r]))
        units = [tuple(r * n + c for c in range(n)) for r in range(n)]
        units += [tuple(r * n + c for r in range(n)) for c in range(n)]
        row_of = [i // n for i in range(n * n)]
        col_of = [n + i % n for i in range(n * n)]
        got = (tuple(peers), tuple(units), row_of, col_of)
        _layouts[n] = got
    return got


def solve(n, givens, ineqs):
    m = n * n
    full = (1 << n) - 1
    peers, units, row_of, col_of = layout(n)
    given_count = 0
    for g in givens:
        if g:
            given_count += 1
    # On sparse large grids the search runs deep and rescanning every
    # row and column for hidden singles after each guess dominates;
    # there only units holding a changed cell are rescanned. Dense or
    # small grids finish shallow, where that bookkeeping would cost
    # more than the full scan it saves.
    dirty_mode = n >= 7 and given_count * 3 <= m
    # Naked pairs repay their unit scan only on near-empty 8x8 grids,
    # where the nodes they prune are expensive; elsewhere they do not.
    naked_pairs = n >= 8 and given_count <= 8

    # adj[a] holds (other, +1) when other must exceed a, (other, -1)
    # when other must stay below a, so one pass applies both bounds.
    adj = [[] for _ in range(m)]
    for a, b in ineqs:
        adj[a].append((b, 1))
        adj[b].append((a, -1))
    adj = [tuple(x) for x in adj]
    pop = POP
    above = ABOVE
    below = BELOW
    peer_w = PEER_W

    def propagate(mask, queue, root=False):
        inq = bytearray(m)
        for cell in queue:
            inq[cell] = 1
        if dirty_mode:
            dirty = bytearray(2 * n)
            dlist = []
            if root:
                dlist = list(range(2 * n))
                for u in dlist:
                    dirty[u] = 1
            else:
                # The parent mask is already a hidden-single fixpoint,
                # so only the guessed cell's units can gain one first;
                # later changes mark their own units as they happen.
                for cell in queue:
                    u = row_of[cell]
                    if not dirty[u]:
                        dirty[u] = 1
                        dlist.append(u)
                    u = col_of[cell]
                    if not dirty[u]:
                        dirty[u] = 1
                        dlist.append(u)
        else:
            dirty = None
            dlist = None
        head = 0
        qappend = queue.append
        dappend = dlist.append if dirty_mode else None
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
                                u = row_of[p]
                                if not dirty[u]:
                                    dirty[u] = 1
                                    dappend(u)
                                u = col_of[p]
                                if not dirty[u]:
                                    dirty[u] = 1
                                    dappend(u)
                            if not inq[p]:
                                inq[p] = 1
                                qappend(p)
                aa = adj[a]
                if aa:
                    keep_big = above[ma] & full
                    keep_small = below[ma]
                    for b, sgn in aa:
                        mb = mask[b]
                        nb = mb & (keep_big if sgn > 0 else keep_small)
                        if nb != mb:
                            if nb == 0:
                                return False
                            mask[b] = nb
                            if dirty_mode:
                                u = row_of[b]
                                if not dirty[u]:
                                    dirty[u] = 1
                                    dappend(u)
                                u = col_of[b]
                                if not dirty[u]:
                                    dirty[u] = 1
                                    dappend(u)
                            if not inq[b]:
                                inq[b] = 1
                                qappend(b)
            if dirty_mode:
                if not dlist:
                    return True
                scan_idx = dlist
                dlist = []
                dappend = dlist.append
                for u in scan_idx:
                    dirty[u] = 0
                scan_units = [units[u] for u in scan_idx]
            else:
                scan_units = units
            placed = False
            for unit in scan_units:
                # One pass gathers everything the unit rules need:
                # values seen once vs more, values already placed as
                # singletons, and repeated two-candidate masks.
                once = 0
                twice = 0
                singletons = 0
                pair_seen = {} if naked_pairs else None
                pair_masks = [] if naked_pairs else None
                for cell in unit:
                    mc = mask[cell]
                    twice |= once & mc
                    once |= mc
                    if mc & (mc - 1) == 0:
                        singletons |= mc
                    elif naked_pairs and pop[mc] == 2:
                        seen = pair_seen.get(mc, 0)
                        if seen == 1:
                            pair_masks.append(mc)
                        elif seen > 1:
                            return False
                        pair_seen[mc] = seen + 1
                if once != full:
                    return False
                if pair_masks:
                    for pm in pair_masks:
                        for cell in unit:
                            mc = mask[cell]
                            if mc != pm and mc & pm:
                                nm = mc & ~pm
                                if nm == 0:
                                    return False
                                mask[cell] = nm
                                placed = True
                                if dirty_mode:
                                    u = row_of[cell]
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dappend(u)
                                    u = col_of[cell]
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dappend(u)
                                if not inq[cell]:
                                    inq[cell] = 1
                                    qappend(cell)
                # Hidden singles still needing placement: a value in
                # exactly one cell of the unit, not already a singleton.
                singles = once & ~twice & ~singletons
                if singles:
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
                                    u = row_of[cell]
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dappend(u)
                                    u = col_of[cell]
                                    if not dirty[u]:
                                        dirty[u] = 1
                                        dappend(u)
                                if not inq[cell]:
                                    inq[cell] = 1
                                    qappend(cell)
            if not dirty_mode and not placed:
                return True
            if dirty_mode and head >= len(queue) and not dlist:
                return True

    def search(mask):
        # Branch on an undecided cell with fewest candidates (MRV).
        # Ties go to the cell whose peers are closest to decided --
        # sum of 1/(candidates-1) over peers -- which measured
        # consistently faster than a static inequality-degree tiebreak
        # across sparse and dense batches alike.
        best_cnt = n + 1
        cands = []
        for i in range(m):
            cnt = pop[mask[i]]
            if cnt > 1:
                if cnt < best_cnt:
                    best_cnt = cnt
                    cands = [i]
                elif cnt == best_cnt:
                    cands.append(i)
        if not cands:
            return mask
        best = cands[0]
        if len(cands) > 1:
            best_score = -1.0
            for i in cands:
                score = 0.0
                for p in peers[i]:
                    score += peer_w[pop[mask[p]]]
                if score > best_score:
                    best_score = score
                    best = i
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
    # root; every other cell starts full with nothing to apply.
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
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    out_path = None
    if names:
        with open(os.path.join(in_dir, names[0]), "rb") as fh:
            data = fh.read()
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
    else:
        data = sys.stdin.buffer.read()

    nums = list(map(int, data.split()))
    pos = 1
    chunks = []
    for _ in range(nums[0]):
        n, k = nums[pos], nums[pos + 1]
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
