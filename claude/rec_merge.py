#!/usr/bin/env python3
"""Merge episodes saved by rec.py into one LeRobot dataset, ready for SmolVLA fine-tuning.

usage: python rec_merge.py [--sessions 'rec_*'] [--out NAME] [--with ROOT ...] [--source claude,app-jog]
  --sessions  which recorder/datasets/<session> folders to take (glob, default all)
  --with      other LeRobot dataset folders to include, e.g. the original training data, so the fine-tuned
              model keeps what it already knew
  --source    only episodes whose source label is in this list
Output: recorder/merged/<NAME>/ plus sources.json listing what went in.
"""
import argparse, glob, json, os, shutil, sys, time
from collections import Counter
from pathlib import Path

HERE_REC = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("AGENT2VLA_CODE", str(HERE_REC.parent / "robot" / "common")))
from config import WORK
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.dataset_tools import merge_datasets

ap = argparse.ArgumentParser()
ap.add_argument("--sessions", default="*"); ap.add_argument("--out", default=time.strftime("recmix_%m%d_%H%M"))
ap.add_argument("--with", dest="extra", nargs="*", default=[]); ap.add_argument("--source", default="")
A = ap.parse_args()
R = WORK / "recorder"; OUT = R / "merged" / A.out
want = set(s for s in A.source.split(",") if s)

roots, meta = [], {}
for sdir in sorted(glob.glob(str(R / "datasets" / A.sessions))):
    info = {}
    p = Path(sdir) / "episodes.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try: d = json.loads(line); info[d["episode"]] = d
            except (ValueError, KeyError): pass
    for ep in sorted(Path(sdir).glob("ep_*")):
        if not (ep / "meta" / "info.json").exists(): continue
        m = info.get(ep.name, {})
        if want and m.get("source") not in want: continue
        roots.append(ep); meta[str(ep)] = m
roots += [Path(x) for x in A.extra]
if not roots: sys.exit("nothing to merge: no saved episodes found" + (f" with source in {sorted(want)}" if want else ""))

dss, used = [], []
for r in roots:
    try: d = LeRobotDataset(repo_id="local/" + r.name, root=r, video_backend="pyav")
    except Exception as ex: print(f"skip {r}: cannot open ({ex})"); continue
    if d.meta.total_episodes == 0: print(f"skip {r}: empty"); continue
    if dss and set(d.meta.features) != set(dss[0].meta.features): print(f"skip {r}: different features"); continue
    if dss and d.fps != dss[0].fps: print(f"skip {r}: fps {d.fps} != {dss[0].fps}"); continue
    dss.append(d); used.append(str(r))
print(f"merging {len(dss)} datasets, {sum(d.meta.total_episodes for d in dss)} episodes, {sum(d.meta.total_frames for d in dss)} frames")
if OUT.exists(): shutil.rmtree(OUT)
if len(dss) == 1: shutil.copytree(dss[0].root, OUT)
else: merge_datasets(dss, output_repo_id="local/" + A.out, output_dir=OUT)
m = LeRobotDataset(repo_id="local/" + A.out, root=OUT, video_backend="pyav")
tasks = Counter(m.meta.episodes[i]["tasks"][0] for i in range(m.meta.total_episodes))
json.dump({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "inputs": used, "episode_notes": {k: v for k, v in meta.items() if k in used}}, open(OUT / "sources.json", "w"), indent=1, ensure_ascii=False)
print(f"SUMMARY merged {m.meta.total_episodes} episodes, {m.meta.total_frames} frames ({m.meta.total_frames / m.fps / 60:.1f} min) -> {OUT}")
for t, n in tasks.most_common(): print(f"  {n:4d}  {t}")
it = m[len(m) // 2]; print("check frame:", tuple(it["observation.images.top"].shape), it["task"])
