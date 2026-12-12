"""CPU sets for parallel workers: one physical core each, spread over L3 caches and sockets.

Prints up to N lines, one per worker: the logical CPUs (hyperthreads) of one physical core that this
process may run on, comma-separated, for `taskset -c`. Consecutive workers go to different L3 caches
(and sockets) first, so workers share as little cache as possible. Fewer lines than N mean fewer
allowed cores than workers.

    python -B evaluation/core_layout.py 12
    python -B evaluation/core_layout.py 12 --show      # also print the layout to stderr
"""

import argparse
import os
import subprocess
import sys


def topology():
    """{logical cpu: (socket, l3, core)} from lscpu; L3 falls back to the socket if lscpu lacks it."""
    out = subprocess.run(["lscpu", "-p=CPU,CORE,SOCKET,CACHE"], check=True, capture_output=True, text=True).stdout
    cpus = {}
    for line in out.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu, core, socket, cache = (line.split(",") + [""])[:4]
        caches = cache.split(":")
        l3 = caches[3] if len(caches) >= 4 and caches[3] else socket  # no L3 id: one domain per socket
        cpus[int(cpu)] = (int(socket or 0), int(l3 or 0), int(core))
    return cpus


def layout(n, allowed=None, cpus=None):
    """Up to n CPU lists, one physical core each, round-robin over (socket, L3) domains."""
    allowed = os.sched_getaffinity(0) if allowed is None else set(allowed)
    cpus = topology() if cpus is None else cpus
    cores = {}
    for cpu in sorted(allowed):
        if cpu in cpus:
            socket, l3, core = cpus[cpu]
            cores.setdefault((socket, l3, core), []).append(cpu)
    domains = {}
    for socket, l3, core in sorted(cores):
        domains.setdefault((socket, l3), []).append((socket, l3, core))
    # Interleave sockets: the k-th domain of every socket, then the (k+1)-th, ...
    rank = {}
    for socket, l3 in sorted(domains):
        rank[socket, l3] = sum(1 for s, _ in rank if s == socket)
    order = sorted(domains, key=lambda d: (rank[d], d[0]))
    picked = []
    while len(picked) < n and any(domains.values()):
        for d in order:
            if domains[d] and len(picked) < n:
                picked.append(cores[domains[d].pop(0)])
    return picked


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("n", type=int, help="number of workers")
    parser.add_argument("--show", action="store_true", help="print the chosen layout to stderr")
    args = parser.parse_args()
    cpus = topology()
    picked = layout(args.n, cpus=cpus)
    for cpu_list in picked:
        print(",".join(map(str, cpu_list)))
    if args.show:
        allowed = os.sched_getaffinity(0)
        print(f"{len(allowed)} allowed logical CPUs; {len(picked)} worker core(s):", file=sys.stderr)
        for k, cpu_list in enumerate(picked):
            socket, l3, core = cpus[cpu_list[0]]
            print(f"  worker {k:2d}: cpus {cpu_list}  core {core}  socket {socket}  L3 {l3}", file=sys.stderr)


if __name__ == "__main__":
    main()
