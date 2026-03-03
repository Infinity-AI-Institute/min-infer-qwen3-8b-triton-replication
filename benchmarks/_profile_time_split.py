"""Profile decode vs mixed step time split."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch, time, random
from inference.paged_runtime import PagedRuntime, PagedRuntimeConfig

config = PagedRuntimeConfig(model_id='Qwen/Qwen3-8B-FP8')
rt = PagedRuntime(config)
rt.load()

dt = [0.0]  # decode time
mt = [0.0]  # mixed time
ds = [0]    # decode steps
ms = [0]    # mixed steps
dr = [0]    # decode graph replays
orig_ms = rt._run_decode_cb_multistep
orig_cb = rt._run_decode_cb

def tms(decode_seqs, K):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = orig_ms(decode_seqs, K)
    torch.cuda.synchronize()
    dt[0] += time.perf_counter() - t0
    ds[0] += 1
    dr[0] += K
    return r

def tcb(decode_seqs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = orig_cb(decode_seqs)
    torch.cuda.synchronize()
    dt[0] += time.perf_counter() - t0
    ds[0] += 1
    dr[0] += 1
    return r

rt._run_decode_cb_multistep = tms
rt._run_decode_cb = tcb

random.seed(42)
for i in range(220):
    isl = random.randint(4096, 8192)
    ids = list(range(100, 100 + isl))
    osl = random.randint(512, 1024)
    rt.submit_ids(ids, max_new_tokens=osl, ignore_eos=True)

t0 = time.perf_counter()
sc = 0
while rt.scheduler.has_work():
    is_m = bool(rt.scheduler._waiting or rt.scheduler._prefilling)
    ts = time.perf_counter()
    rt.step()
    if is_m:
        torch.cuda.synchronize()
        mt[0] += time.perf_counter() - ts
        ms[0] += 1
    sc += 1

tt = time.perf_counter() - t0
oh = tt - dt[0] - mt[0]

print("Total: %.2fs  Steps: %d" % (tt, sc))
if ds[0] > 0:
    print("Decode: %.2fs (%.1f%%)  calls=%d  replays=%d  avg_K=%.1f  ms/replay=%.3f" % (
        dt[0], dt[0]/tt*100, ds[0], dr[0], dr[0]/ds[0], dt[0]/dr[0]*1000))
if ms[0] > 0:
    print("Mixed: %.2fs (%.1f%%)  calls=%d  ms/call=%.1f" % (
        mt[0], mt[0]/tt*100, ms[0], mt[0]/ms[0]*1000))
print("Overhead: %.2fs (%.1f%%)" % (oh, oh/tt*100))
