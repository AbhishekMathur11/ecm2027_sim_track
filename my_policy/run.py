"""Policy client. ECM27_EVAL_ENDPOINT=host:port run.py [policy files] ; no arguments are needed.
Policy files: one trained .pt, or demo references (.npz) for the demo-following controller."""
import argparse, glob, json, os, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import grpc
from examples.policy_docker.example_policy import decode, pb, PolicyClient


def maker(files):
    if files[0].endswith(".pt"):
        from learned import Learned
        styles = [int(x) for x in os.environ.get("STYLES", "").split()]      # testing only: fixed style per robot
        return lambda i: Learned(files[0], styles[i] if i < len(styles) else None)
    from tracker import Tracker
    return lambda i: Tracker(files)


ap = argparse.ArgumentParser()
ap.add_argument("policy", nargs="*", default=os.environ.get("POLICY_FILES", "").split() or
                glob.glob(str(HERE / "weights/final.pt")) or sorted(glob.glob(str(HERE / "reference/*.npz"))))
ap.add_argument("--max_steps", type=int, default=0, help="testing only: stop after this many (0: never)")
ap.add_argument("--episodes", type=int, default=0, help="testing only: stop after this many (0: never)")
ap.add_argument("--log"); args = ap.parse_args()
make = maker(args.policy)
ch = grpc.insecure_channel(os.environ["ECM27_EVAL_ENDPOINT"], options=[("grpc.max_receive_message_length", 64*1024*1024)])
grpc.channel_ready_future(ch).result(timeout=300*60)
client, WAIT = PolicyClient(ch), 300*60
policies, done, step, t0 = {}, 0, 0, time.time()
log = open(args.log, "w") if args.log else None
tr = client.get_observation(pb.Empty(), timeout=WAIT)
while not args.max_steps or step < args.max_steps:
    for i, (a, b) in enumerate(zip(tr.terminated, tr.truncated)):
        if a or b:
            print(f"step {step} env {i} ended terminated={a} truncated={b}", flush=True); done += 1
            if i in policies: policies[i].reset()
    if args.episodes and done >= args.episodes: break
    rows = []
    for i, o in enumerate(tr.observations):
        if i not in policies: policies[i] = make(i)
        p = policies[i]
        rows.append(p.act(decode(o)))
        if log and step % 10 == 0: log.write(json.dumps(dict(step=step, env=i, **p.info)) + "\n"); log.flush()
    if step % 250 == 0: print(step, f"{time.time()-t0:.0f}s", policies[0].info, flush=True)
    try:
        tr = client.step(pb.ActionBatch(actions=[pb.Action(values=r) for r in rows]), timeout=WAIT)
    except grpc.RpcError as e:            # same recovery as the official example
        if e.code() != grpc.StatusCode.FAILED_PRECONDITION: raise
        tr = client.get_observation(pb.Empty(), timeout=WAIT)
    step += 1
