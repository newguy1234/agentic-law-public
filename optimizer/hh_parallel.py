"""Run hh_features.py over N worker processes sharing one saved corpus index."""
import argparse, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('rest', nargs=argparse.REMAINDER, help='arguments passed to hh_features.py (must include --index)')
    args = ap.parse_args()
    script = str(Path(__file__).resolve().parent / 'hh_features.py')
    rest = [a for a in args.rest if a != '--']
    started = time.monotonic()
    subprocess.run([sys.executable, script, *rest, '--index-only', '--threads', '0'], check=True)
    print(f'index ready after {time.monotonic()-started:.0f}s; starting {args.workers} workers', flush=True)
    logs = [open(Path(rest[rest.index('--out') + 1]).parent / f'worker{i}.log', 'w', encoding='utf-8') for i in range(args.workers)]
    procs = [subprocess.Popen([sys.executable, script, *rest, '--shard', f'{i}/{args.workers}', '--threads', str(args.threads)],
                              stdout=logs[i], stderr=subprocess.STDOUT) for i in range(args.workers)]
    codes = [p.wait() for p in procs]
    print(f'workers finished with codes {codes} after {time.monotonic()-started:.0f}s', flush=True)
    sys.exit(max(codes))


if __name__ == '__main__':
    main()
