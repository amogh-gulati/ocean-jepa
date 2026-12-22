"""Fast data access (2026-12-16). The token trainers read and converted float16 -> float32 on the CPU, one frame at a time,
which left the GPU ~80% idle. GPUFrames keeps the needed OM4 frames on the GPU as float16 (about 10 MB each) and converts
there; Prefetch reads random CM4 frames with background threads. Values are identical to the old path."""
import concurrent.futures as cf
from collections import deque
import numpy as np, torch


class GPUFrames:
    """Frames 0..n-1 of a memmapped array on the GPU in their stored dtype; get(ids) returns float32 (len(ids), ...)."""
    def __init__(self, arr, n, dev, chunk=64, workers=8):
        self.data = torch.empty((n, *arr.shape[1:]), dtype=torch.from_numpy(np.array(arr[:1])).dtype, device=dev)
        spans = [(s, min(s+chunk, n)) for s in range(0, n, chunk)]
        with cf.ThreadPoolExecutor(workers) as ex:
            for k in range(0, len(spans), workers):                       # at most `workers` chunks in host memory
                part = spans[k:k+workers]
                for (s, e), a in zip(part, ex.map(lambda q: np.array(arr[q[0]:q[1]]), part)):
                    self.data[s:e] = torch.from_numpy(a).to(dev)

    def get(self, ids):
        return self.data[torch.as_tensor(np.asarray(ids), dtype=torch.long, device=self.data.device)].float()


class Prefetch:
    """Endless batches of `n` random clips of `frames` consecutive frames of `arr`, read by threads `depth` batches ahead.
    Returns (n*frames, ...)."""
    def __init__(self, arr, n, rng, dev, workers=16, depth=8, frames=1):
        self.arr, self.n, self.rng, self.dev, self.frames = arr, n, rng, dev, frames
        self.ex = cf.ThreadPoolExecutor(workers); self.q = deque(self._submit() for _ in range(depth))

    def _submit(self):
        return [self.ex.submit(lambda i: np.array(self.arr[i:i+self.frames]), int(i)) for i in self.rng.integers(0, len(self.arr)-self.frames+1, self.n)]

    def next(self):
        batch = [f.result() for f in self.q.popleft()]; self.q.append(self._submit())
        return torch.from_numpy(np.concatenate(batch)).pin_memory().to(self.dev, non_blocking=True).float()
