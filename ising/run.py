"""Recompute the Ising experiment, with the paper's original seeds and schedule."""
from pathlib import Path
import argparse
import concurrent.futures
import json
import time
import numpy as np
from engine import trajectory
from model import build_model, MODEL_RTOL

ROOT = Path(__file__).resolve().parent
WORKER_MODEL = None


def worker(job):
    global WORKER_MODEL
    cfg, m, run, randomized, checkpoints, folder = job
    path = Path(folder) / f'm{m}_r{run}_{"random" if randomized else "deterministic"}.npz'
    if path.exists():
        return f"skip {path.name}"
    if WORKER_MODEL is None:
        WORKER_MODEL = build_model(cfg["ell"], cfg["beta"], cfg["field"])
    A, v, observable = WORKER_MODEL
    start = int(np.random.default_rng(cfg["seed"] + run).integers(len(v)))
    seed = cfg["seed"] + run * 100003 + m * 31
    tick = time.monotonic()
    result, stop, mass = trajectory(A.indptr, A.indices, A.data, 1., 0, v,
                                    observable, m, start, seed, randomized,
                                    checkpoints, cfg["burn"])
    np.savez_compressed(path, result=result, l1_error=2 * result[:, :, 1],
                        stopped=stop, max_mass_error=mass, seed=seed, start=start, m=m)
    return f"{path.name}: {time.monotonic()-tick:.1f}s; mass error {mass:.3g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "ising")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--ell", type=int, default=4)
    parser.add_argument("--beta", type=float, default=.45)
    parser.add_argument("--field", type=float, default=.25)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--burn", type=int, default=10000)
    parser.add_argument("--end", type=int, default=20000)
    parser.add_argument("--m", nargs="+", type=int,
                        default=[64,128,256,512,1000,2000,4000,8000,16000,32000])
    parser.add_argument("--time-m", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    if not 0 <= args.burn < args.end or args.runs < 1 or args.workers < 1:
        parser.error("require 0 <= burn < end, and positive runs/workers")
    A, v, _ = build_model(args.ell, args.beta, args.field)
    if min(args.m) < 1 or max(args.m) > len(v) or args.time_m not in args.m:
        parser.error("budgets must be in [1,n], and time-m must be one of the budgets")
    cfg = dict(name="ising", runs=args.runs, mgrid=args.m, burn=args.burn,
               end=args.end, time_m=args.time_m, seed=args.seed,
               ell=args.ell, beta=args.beta, field=args.field,
               metrics=["l2", "total_variation", "magnetization"], quantiles=[.2,.8],
               derived_metrics={"l1_error":"2 * result[:, :, 1]; axes: checkpoint, raw/average"},
               compression="ordered pivotal in deterministic CSC discovery order; large entries exact; remaining weights equal the threshold",
               deterministic_ties="first in deterministic CSC discovery order",
               deterministic_stop="maximum coordinate change < 2e-14; final iterate subsequently held fixed",
               raw_error_statistic="mean of individual run norms, not norm of mean vector")
    checkpoints = np.unique(np.r_[0, np.geomspace(1,args.end,100).astype(int),
                                  np.linspace(args.burn+1,args.end,101).astype(int),
                                  args.burn,args.end]).astype(np.int64)
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / "config.json"
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        # The original archive predates explicit model parameters in config.json.
        for key, value in {"ell":4,"beta":.45,"field":.25}.items():
            previous.setdefault(key,value)
        changed = [key for key in ["name","runs","mgrid","burn","end","time_m","seed","ell","beta","field"]
                   if previous.get(key) != cfg[key]]
        if changed:
            raise RuntimeError(f"Cached settings differ ({changed}); choose a new --output directory")
    else:
        config_path.write_text(json.dumps(cfg,indent=2)+"\n")
    if (folder / "checkpoints.npy").exists():
        if not np.array_equal(np.load(folder / "checkpoints.npy"),checkpoints):
            raise RuntimeError("Cached checkpoint schedule differs")
        # Allow only componentwise libm/normalization roundoff when checking a
        # cache produced on another platform; scientific settings remain exact.
        np.testing.assert_allclose(np.load(folder / "target.npy"), v,
                                   rtol=MODEL_RTOL, atol=0,
                                   err_msg="Cached target differs beyond model-generation roundoff")
    else:
        np.save(folder / "checkpoints.npy",checkpoints)
        np.save(folder / "target.npy",v)
    jobs = [(cfg,m,run,randomized,checkpoints,str(folder))
            for run in range(args.runs) for m in args.m for randomized in [False,True]]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for message in pool.map(worker,jobs,chunksize=1):
            print(message,flush=True)

if __name__ == "__main__":
    main()
