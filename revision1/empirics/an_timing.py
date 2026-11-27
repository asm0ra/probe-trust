"""wall-clock cost of scoring a client (96 + 96 probe forward passes, 3-step output) per client and batched, CPU and GPU, vs local training; N = 207..10,000 (all measured).
Model weights are randomly perturbed copies of one GRU (3,555 parameters): the cost does not depend on the weight values. Peak CPU memory is measured in a fresh process per case."""
import time, subprocess, resource, platform
from common import *
from model import GRUForecaster
from fedavg import masked_loss
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p

d = TrafficData("metr_la")


def models(N, seed=0):
    torch.manual_seed(seed); base = p2v(GRUForecaster().parameters()).detach()
    return base[None] + 0.01 * torch.randn(N, len(base))


def probes(dev):
    a = bfl.make_probes(d, dev, norm=True); b = bfl.make_probes_free(d, dev, norm=True)
    return torch.cat([a[0], b[0]]), torch.cat([a[1], b[1]])


def weights_from(pred, last, delta, tau):          # pred (M,192,3) mph
    up = (pred[:, :96] - (last[None, :96, None] + delta)).clamp(min=0).mean((1, 2)); dn = ((last[None, 96:, None] - delta) - pred[:, 96:]).clamp(min=0).mean((1, 2))
    return torch.exp(-(up + dn) / tau)


@torch.no_grad()
def score_batched(P, X, last, chunk):
    w = []
    for i in range(0, len(P), chunk):
        Pm = P[i:i + chunk]; pred = bfl.fwd_gru(Pm, X[None].expand(len(Pm), -1, -1, -1)) * d.std + d.mean
        w.append(weights_from(pred, last, 0.5 * d.std, 0.1 * d.std))
    w = torch.cat(w); agg = (w[:, None] * P).sum(0) / w.sum()
    return w


@torch.no_grad()
def score_loop(P, X, last, net):                   # one submitted model after another with torch.nn.GRU, as a server without batching would do
    w = []
    for i in range(len(P)):
        v2p(P[i], net.parameters()); w.append(weights_from((net(X) * d.std + d.mean)[None], last, 0.5 * d.std, 0.1 * d.std))
    return torch.cat(w)


def timeit(f, dev, reps, warm=1):
    for _ in range(warm): f()
    ts = []
    for _ in range(reps):
        if dev == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); f()
        if dev == "cuda": torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return dict(median_s=float(np.median(ts)), min_s=float(min(ts)), max_s=float(max(ts)), reps=reps)


def rss_mb(key="VmRSS"):
    return int([l for l in open("/proc/self/status") if l.startswith(key)][0].split()[1]) / 1024


def child(mode, N, threads, chunk):
    """VmHWM is dominated by loading the libraries, so the current RSS is sampled every millisecond during scoring."""
    import threading
    torch.set_num_threads(threads); X, last = probes("cpu"); before = rss_mb(); P = models(N); peak = [rss_mb()]; stop = threading.Event()

    def poll():
        while not stop.is_set(): peak[0] = max(peak[0], rss_mb()); time.sleep(0.001)

    th = threading.Thread(target=poll); th.start()
    t = time.perf_counter(); score_batched(P, X, last, chunk) if mode == "batched" else score_loop(P, X, last, GRUForecaster()); dt = time.perf_counter() - t
    peak[0] = max(peak[0], rss_mb()); stop.set(); th.join()
    print(json.dumps(dict(rss_loaded_process_MB=before, lifetime_peak_MB=rss_mb("VmHWM"), extra_during_scoring_incl_models_MB=peak[0] - before, first_call_s=dt)))


def local_train(dev, steps=20, batch=64):
    net = GRUForecaster().to(dev); series = d.series.to(dev); starts = torch.from_numpy(d._starts["train"]).to(dev); ax = torch.arange(IN_LEN, device=dev); ay = torch.arange(OUT_LEN, device=dev); n = len(starts)

    def f():
        opt = torch.optim.Adam(net.parameters(), lr=0.003)
        for _ in range(steps):
            st = starts[torch.randint(0, n, (batch,), device=dev)]; x = series[st[:, None] + ax, 3]; yy = series[st[:, None] + IN_LEN + ay, 3]
            opt.zero_grad(); masked_loss(net(x), yy[..., 0], yy[..., 1]).backward(); opt.step()
    return f


def train_batched(dev, N=207, steps=20, batch=64):
    series = d.series.to(dev); starts = torch.from_numpy(d._starts["train"]).to(dev); ax = torch.arange(IN_LEN, device=dev); ay = torch.arange(OUT_LEN, device=dev); cl = torch.arange(N, device=dev); P0 = models(N).to(dev)

    def f():
        P = P0.clone().requires_grad_(True); opt = torch.optim.Adam([P], lr=0.003)
        for _ in range(steps):
            st = starts[torch.randint(0, len(starts), (N, batch), device=dev)]; x = series[st[..., None] + ax, cl[:, None, None]]; yy = series[st[..., None] + IN_LEN + ay, cl[:, None, None]]
            loss = (((bfl.fwd_gru(P, x) - yy[..., 0]).abs() * yy[..., 1]).sum((1, 2)) / yy[..., 1].sum((1, 2)).clamp(min=1)).sum(); opt.zero_grad(); loss.backward(); opt.step()
    return f


def memory_part(R):
    R["cpu_memory_fresh_process"] = {}
    for mode in ("batched", "loop"):
        for N in (1, 207, 1000, 10000):
            o = subprocess.run([sys.executable, __file__, mode, str(N), "16", "256"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
            R["cpu_memory_fresh_process"][f"{mode}_{N}"] = json.loads(o); print(mode, N, o, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["memory"]:
        R = json.loads((RES / "timing.json").read_text()); memory_part(R); save("timing.json", R); sys.exit()
    if len(sys.argv) > 1:
        child(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])); sys.exit()
    R = dict(machine=dict(cpu=[l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0], logical_cpus=os.cpu_count(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                          torch=torch.__version__, python=platform.python_version(), loadavg_start=os.getloadavg()),
             memory_static=dict(params=3555, bytes_per_submitted_model=3555 * 4, probe_inputs_bytes=192 * 12 * 2 * 4))
    NS = (1, 207, 228, 325, 1000, 10000); devs = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    R["scoring"] = {}
    for dev in devs:
        for th in ((1, 16) if dev == "cpu" else (4,)):
            torch.set_num_threads(th); X, last = probes(dev); net = GRUForecaster().to(dev)
            key = f"{dev}_{th}threads" if dev == "cpu" else "gpu"; R["scoring"][key] = {}
            for N in NS:
                P = models(N).to(dev); row = {}
                chunks = (256,) if dev == "cpu" else (256, 2048)
                for ch in chunks:
                    if ch > N and ch != chunks[0]: continue
                    if dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated()
                    row[f"batched_chunk{ch}"] = timeit(lambda: score_batched(P, X, last, ch), dev, 7 if N <= 1000 else 3)
                    if dev == "cuda": row[f"batched_chunk{ch}"]["gpu_peak_scoring_MB"] = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
                if N <= 1000 or dev == "cpu" or True:
                    row["loop_nnGRU"] = timeit(lambda: score_loop(P, X, last, net), dev, 7 if N <= 325 else 3, warm=1 if N <= 1000 else 0)
                R["scoring"][key][str(N)] = row; print(key, N, {k: round(v["median_s"], 4) for k, v in row.items()}, flush=True)
    R["local_training_one_client"] = {}
    for dev in devs:
        for th in ((1, 16) if dev == "cpu" else (4,)):
            torch.set_num_threads(th); key = f"{dev}_{th}threads" if dev == "cpu" else "gpu"
            R["local_training_one_client"][key] = timeit(local_train(dev), dev, 15, warm=2); print("train", key, R["local_training_one_client"][key], flush=True)
    R["local_training_batched_207_clients"] = {}
    for dev in devs:
        torch.set_num_threads(16 if dev == "cpu" else 4)
        R["local_training_batched_207_clients"]["gpu" if dev == "cuda" else "cpu_16threads"] = timeit(train_batched(dev), dev, 3); print("train batched", dev, flush=True)
    memory_part(R)
    R["machine"]["loadavg_end"] = os.getloadavg()
    save("timing.json", R)
