import os
import sys


def solve(n, givens, ineqs):
    m = n * n
    full = (1 << n) - 1
    # gt_mask[v]: bits for values < v ; lt_mask[v]: bits for values > v
    gt_mask = [0] * (n + 2)
    lt_mask = [0] * (n + 2)
    for v in range(1, n + 1):
        gt_mask[v] = (1 << (v - 1)) - 1
        lt_mask[v] = full ^ ((1 << v) - 1)

    peers = []
    for i in range(m):
        r, c = divmod(i, n)
        ps = [r * n + cc for cc in range(n) if cc != c]
        ps += [rr * n + c for rr in range(n) if rr != r]
        peers.append(ps)

    # bigger[a]: cells that must exceed a ; smaller[a]: cells below a
    bigger = [[] for _ in range(m)]
    smaller = [[] for _ in range(m)]
    degree = [0] * m
    for a, b in ineqs:
        bigger[a].append(b)
        smaller[b].append(a)
        degree[a] += 1
        degree[b] += 1

    units = [[r * n + c for c in range(n)] for r in range(n)]
    units += [[r * n + c for r in range(n)] for c in range(n)]

    def propagate(mask, queue):
        inq = bytearray(m)
        for cell in queue:
            inq[cell] = 1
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
                    bit = ma
                    for p in peers[a]:
                        mp = mask[p]
                        if mp & bit:
                            mp &= ~bit
                            if mp == 0:
                                return False
                            mask[p] = mp
                            if not inq[p]:
                                inq[p] = 1
                                queue.append(p)
                # every bigger cell must exceed a's smallest possible
                # value (so it can never hold 1, even before a narrows),
                # and every smaller cell must stay below a's largest
                keep = lt_mask[(ma & -ma).bit_length()]
                for b in bigger[a]:
                    mb = mask[b]
                    nb = mb & keep
                    if nb != mb:
                        if nb == 0:
                            return False
                        mask[b] = nb
                        if not inq[b]:
                            inq[b] = 1
                            queue.append(b)
                keep = gt_mask[ma.bit_length()]
                for b in smaller[a]:
                    mb = mask[b]
                    nb = mb & keep
                    if nb != mb:
                        if nb == 0:
                            return False
                        mask[b] = nb
                        if not inq[b]:
                            inq[b] = 1
                            queue.append(b)
            # hidden singles: a value fitting in only one cell of a row
            # or column must go there; fitting nowhere is a contradiction
            placed = False
            for unit in units:
                once = 0
                twice = 0
                for cell in unit:
                    mc = mask[cell]
                    twice |= once & mc
                    once |= mc
                if once != full:
                    return False
                singles = once & ~twice
                while singles:
                    bit = singles & -singles
                    singles ^= bit
                    for cell in unit:
                        if mask[cell] & bit:
                            if mask[cell] != bit:
                                mask[cell] = bit
                                placed = True
                                if not inq[cell]:
                                    inq[cell] = 1
                                    queue.append(cell)
                            break
            if not placed:
                return True

    def search(mask):
        # branch on the undecided cell with fewest candidates (MRV),
        # ties broken toward the cell in the most inequalities
        best = -1
        best_key = None
        for i in range(m):
            cnt = mask[i].bit_count()
            if cnt > 1:
                key = (cnt, -degree[i])
                if best_key is None or key < best_key:
                    best_key = key
                    best = i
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
    for i, g in enumerate(givens):
        if g:
            mask[i] = 1 << (g - 1)
    if not propagate(mask, list(range(m))):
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
