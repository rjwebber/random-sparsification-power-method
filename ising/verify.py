"""Check the Ising model, archived measurements, and exact trajectory replay.

This is a short verification, not a fresh full 200-trajectory experiment.
The full original compression diagnostics are in test_compression.py.
"""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
from scipy.sparse import load_npz
from model import build_model, MODEL_RTOL
from engine import trajectory
from compression import compress, seed_compression

ROOT = Path(__file__).resolve().parent


def verify(data):
    cfg = json.loads((data / "config.json").read_text())
    A, v, observable = build_model()
    reference = ROOT.parent / "mixing" / "ising"
    archived_A = load_npz(reference / "A_ising4.npz").tocsc()
    archived_v = np.load(reference / "stationary.npy")
    # Regeneration tests the model independently, while allowing only a tiny
    # componentwise relative discrepancy from libm/reduction roundoff. Frozen
    # inputs below keep that discrepancy out of the algorithm/RNG replay.
    np.testing.assert_array_equal(v.shape, archived_v.shape)
    np.testing.assert_allclose(v, archived_v, rtol=MODEL_RTOL, atol=0,
                               err_msg="Regenerated Gibbs vector differs beyond roundoff")
    np.testing.assert_array_equal(A.indptr, archived_A.indptr)
    np.testing.assert_array_equal(A.indices, archived_A.indices)
    np.testing.assert_allclose(A.data, archived_A.data, rtol=MODEL_RTOL, atol=0,
                               err_msg="Regenerated transition probabilities differ beyond roundoff")
    np.testing.assert_array_equal(archived_v,np.load(data / "target.npy"))
    model_comparison = dict(
        relative_tolerance=float(MODEL_RTOL), absolute_tolerance=0.,
        target_max_relative_difference=float(np.max(np.abs(v-archived_v)/archived_v)),
        matrix_max_relative_difference=float(np.max(np.abs(A.data-archived_A.data)/archived_A.data)),
        target_bitwise_identical=bool(np.array_equal(v,archived_v)),
        matrix_bitwise_identical=bool(np.array_equal(A.data,archived_A.data)),
        sparse_index_arrays_bitwise_identical=True)
    column_error = float(np.max(np.abs(A.sum(axis=0)-1)))
    residual = float(np.abs(A @ v-v).sum())
    assert column_error < 1e-14 and residual < 1e-14
    # Reversibility provides an independent test of transition signs/orientation.
    flow = A.multiply(v[np.newaxis,:]).tocsr()
    balance = flow-flow.T
    balance_error = float(np.max(np.abs(balance.data))) if balance.nnz else 0.
    assert balance_error < 1e-15
    small, smallv, _ = build_model(ell=2)
    assert np.all(np.diff(small.indptr)==5)
    assert np.isclose(small[0,0],1-1/(1+np.exp(2*.45*(2-.25))),atol=1e-14), small[0,0]
    assert np.abs(small @ smallv-smallv).sum() < 1e-14
    checkpoints = np.load(data / "checkpoints.npy")
    checked = 0
    for m in cfg["mgrid"]:
        for run in range(cfg["runs"]):
            for method in ["deterministic","random"]:
                path=data / f"m{m}_r{run}_{method}.npz"
                with np.load(path) as record:
                    result=record["result"]
                    assert result.shape==(len(checkpoints),2,3), path
                    assert int(record["m"])==m
                    assert int(record["seed"])==cfg["seed"]+run*100003+m*31
                    assert int(record["start"])==int(np.random.default_rng(cfg["seed"]+run).integers(len(v)))
                    assert float(record["max_mass_error"]) < 1e-8
                    assert np.isfinite(result[:,0,:]).all()
                    assert np.isfinite(result[checkpoints>cfg["burn"],1,:]).all()
                    if "l1_error" in record:
                        assert np.array_equal(record["l1_error"],2*result[:,:,1],equal_nan=True)
                checked+=1
    # Replay original small-budget trajectories using the frozen original model.
    # This isolates algorithm/RNG reproducibility from exp()/sum() differences in
    # model regeneration. Inputs, stream, ordering, and errors remain bitwise checks.
    replay=[]
    selected=checkpoints[checkpoints<=200]
    for m, run, randomized in [(64,0,False),(64,0,True),(128,1,True)]:
        path=data / f'm{m}_r{run}_{"random" if randomized else "deterministic"}.npz'
        with np.load(path) as record:
            result, _, mass=trajectory(archived_A.indptr,archived_A.indices,archived_A.data,
                                       1.,0,archived_v,observable,
                                       m,int(record["start"]),int(record["seed"]),
                                       randomized,selected,cfg["burn"])
            assert np.array_equal(result,record["result"][:len(selected)],equal_nan=True),path
            assert mass < 1e-10
        replay.append(path.name)
    # Independent support/mass and unbiased-mean check on a small vector.
    y=np.array([.60,.16,.08,.06,.04,.03,.02,.01])
    mean=np.zeros(len(y)); seed_compression(73423)
    trials=10000
    for _ in range(trials):
        ix,values=compress(y,4,True)
        assert len(ix)==4 and len(np.unique(ix))==4
        assert np.isclose(values.sum(),y.sum(),atol=1e-13)
        mean[ix]+=values/trials
    assert np.max(np.abs(mean-y)) < .007
    return dict(status="passed",archived_trajectories_checked=checked,
                model_comparison=model_comparison,
                column_mass_error=column_error,stationary_residual_l1=residual,
                detailed_balance_error=balance_error,bitwise_replay=replay,
                replay_last_iteration=int(selected[-1]),
                compression_mean_max_error=float(np.max(np.abs(mean-y))),
                original_data_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in sorted(data.glob("*.npz"))})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT / "data" / "ising")
    parser.add_argument("--report",type=Path,default=ROOT / "verification.json")
    args=parser.parse_args()
    report=verify(args.data)
    args.report.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="original_data_sha256"},indent=2))

if __name__=="__main__":
    main()
