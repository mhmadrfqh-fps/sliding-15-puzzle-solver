"""Exact 15-puzzle solver: A* guided by additive pattern databases.

Three disjoint partitions of the 15 tiles into groups of five are used.
For each group a pattern database was built offline (0-1 BFS over the
abstract space of the five pattern tiles plus the blank, where moving a
pattern tile costs 1 and moving the blank past another tile costs 0).
The stored value for a placement of the five tiles is the minimum of
that abstract distance over all blank cells, minus the group's Manhattan
distance, divided by two (the difference is always even).  Hence for a
board, Manhattan distance + 2 * (sum of the three stored values of one
partition) is a lower bound on the number of moves: in any solution the
moves of the tiles of one group number at least that group's abstract
distance, and the groups of a partition are disjoint.  The maximum over
the three partitions is therefore also an admissible bound, and A* with
reopening (a board may be pushed again when reached with fewer moves)
returns the exact optimum when the solved board is popped.

table.txt holds the nine group tables (base64 of zlib-compressed,
nibble-packed bytes).  A table is indexed by the five tile positions
packed as nibbles, so during the search only the group containing the
moved tile changes its index, by a single integer addition.
"""

import base64
import heapq
import os
import zlib

PARTITIONS = (
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 6, 7), (4, 8, 11, 12, 15), (5, 9, 10, 13, 14)),
)

MAN = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    for _c in range(16):
        MAN[_t][_c] = abs(_c // 4 - (_t - 1) // 4) + abs(_c % 4 - (_t - 1) % 4)

# NEIGH[blank] = tuple of (cell, 4*cell, manhattan deltas by tile,
#                          board-integer delta factor, blank - cell)
NEIGH = []
for _b in range(16):
    _r, _col = _b // 4, _b % 4
    _cells = []
    if _r > 0:
        _cells.append(_b - 4)
    if _r < 3:
        _cells.append(_b + 4)
    if _col > 0:
        _cells.append(_b - 1)
    if _col < 3:
        _cells.append(_b + 1)
    NEIGH.append(tuple(
        (nb, 4 * nb,
         [MAN[t][_b] - MAN[t][nb] for t in range(16)],
         (1 << (4 * _b)) - (1 << (4 * nb)),
         _b - nb)
        for nb in _cells))

_INFO = None


def load_tables():
    """Read table.txt and build per-tile group information."""
    global _INFO
    if _INFO is not None:
        return _INFO
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.txt")
    with open(path, "rb") as fh:
        packed = zlib.decompress(base64.b64decode(fh.read()))
    lo = bytes(b & 15 for b in range(256))
    hi = bytes(b >> 4 for b in range(256))
    tables = []
    half = 1 << 19  # 524288 packed bytes per table of 2**20 entries
    for i in range(9):
        chunk = packed[i * half:(i + 1) * half]
        arr = bytearray(1 << 20)
        arr[0::2] = chunk.translate(lo)
        arr[1::2] = chunk.translate(hi)
        tables.append(bytes(arr))
    # INFO[tile] = for each partition: (group shift in pack, shift in
    # group index, shift in pack, table)
    info = [None] * 16
    for t in range(16):
        entries = []
        for pi, partition in enumerate(PARTITIONS):
            for gi, group in enumerate(partition):
                if t in group:
                    si = group.index(t)
                    entries += [20 * gi, 4 * si, 20 * gi + 4 * si,
                                tables[pi * 3 + gi]]
        info[t] = tuple(entries)
    _INFO = info
    return info


def solve(board):
    """Return the exact minimum number of moves for one board."""
    pos = [0] * 16
    for cell, t in enumerate(board):
        pos[t] = cell
    blank = pos[0]
    manhattan = 0
    for t in range(1, 16):
        manhattan += MAN[t][pos[t]]
    if manhattan == 0:
        return 0
    info = load_tables()
    packs = []
    corrs = []
    for pi, partition in enumerate(PARTITIONS):
        pack = 0
        corr = 0
        for gi, group in enumerate(partition):
            ix = 0
            for si, t in enumerate(group):
                ix |= pos[t] << (4 * si)
            pack |= ix << (20 * gi)
            corr += info[group[0]][pi * 4 + 3][ix]
        packs.append(pack)
        corrs.append(corr)
    bint = 0
    for cell, t in enumerate(board):
        bint |= t << (4 * cell)
    h = manhattan + 2 * max(corrs)
    boards = [bint]
    # meta packs blank, g, manhattan, three corr sums and previous blank
    meta = [blank | (manhattan << 11) | (corrs[0] << 18)
            | (corrs[1] << 24) | (corrs[2] << 30) | (blank << 42)]
    pack0s = [packs[0]]
    pack1s = [packs[1]]
    pack2s = [packs[2]]
    # heap key: f, then larger g first, then node id
    heap = [(h << 28) | (127 << 21)]
    best = {bint: 0}
    heappop = heapq.heappop
    heappush = heapq.heappush
    boards_append = boards.append
    meta_append = meta.append
    p0_append = pack0s.append
    p1_append = pack1s.append
    p2_append = pack2s.append
    best_get = best.get
    neigh = NEIGH
    while True:
        key = heappop(heap)
        nid = key & 2097151
        b = boards[nid]
        mt = meta[nid]
        blank = mt & 15
        g = (mt >> 4) & 127
        manhattan = (mt >> 11) & 127
        if best_get(b, 999) < g:
            continue
        if manhattan == 0:
            return g
        prev = (mt >> 42) & 15
        corr0 = (mt >> 18) & 63
        corr1 = (mt >> 24) & 63
        corr2 = (mt >> 30) & 63
        pack0 = pack0s[nid]
        pack1 = pack1s[nid]
        pack2 = pack2s[nid]
        ng = g + 1
        for nb, sh_nb, delta, bdiff, d in neigh[blank]:
            if nb == prev:
                continue
            t = (b >> sh_nb) & 15
            nbint = b + t * bdiff
            if best_get(nbint, 999) <= ng:
                continue
            nman = manhattan + delta[t]
            (gsh0, sh0, psh0, tab0,
             gsh1, sh1, psh1, tab1,
             gsh2, sh2, psh2, tab2) = info[t]
            old = (pack0 >> gsh0) & 1048575
            new = old + (d << sh0)
            ncorr0 = corr0 + tab0[new] - tab0[old]
            old = (pack1 >> gsh1) & 1048575
            new = old + (d << sh1)
            ncorr1 = corr1 + tab1[new] - tab1[old]
            old = (pack2 >> gsh2) & 1048575
            new = old + (d << sh2)
            ncorr2 = corr2 + tab2[new] - tab2[old]
            mc = ncorr0
            if ncorr1 > mc:
                mc = ncorr1
            if ncorr2 > mc:
                mc = ncorr2
            f = ng + nman + 2 * mc
            best[nbint] = ng
            boards_append(nbint)
            meta_append(nb | (ng << 4) | (nman << 11) | (ncorr0 << 18)
                        | (ncorr1 << 24) | (ncorr2 << 30) | (blank << 42))
            p0_append(pack0 + (d << psh0))
            p1_append(pack1 + (d << psh1))
            p2_append(pack2 + (d << psh2))
            heappush(heap, (f << 28) | ((127 - ng) << 21)
                     | (len(boards) - 1))


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = None
    for entry in sorted(os.listdir(input_dir)):
        if entry.endswith(".in"):
            name = entry
            break
    with open(os.path.join(input_dir, name), "r", encoding="utf-8") as fh:
        numbers = [int(x) for x in fh.read().split()]
    answers = []
    for i in range(0, len(numbers), 16):
        answers.append(str(solve(numbers[i:i + 16])))
    os.makedirs(output_dir, exist_ok=True)
    out_name = name[:-3] + ".out"
    with open(os.path.join(output_dir, out_name), "w",
              encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
