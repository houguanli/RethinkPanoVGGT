"""Inspect official benchmark data on an offline server, no network needed."""
from pathlib import Path
import numpy as np

for kind in ('train', 'val'):
    paths = sorted(Path('data/fineweb10B').glob(f'fineweb_{kind}_*.bin'))
    print(kind, len(paths), 'files')
    tot = 0
    for path in paths:
        hdr = np.fromfile(path, dtype='<i4', count=256)
        assert hdr.size == 256 and hdr[0] == 20240520 and hdr[1] == 1, path
        n = int(hdr[2])
        assert n == (path.stat().st_size - 1024) // 2, path
        tot += n
        print(' ', path.name, f'{n:,} tokens')
    print(f'{kind} total tokens: {tot:,}')
