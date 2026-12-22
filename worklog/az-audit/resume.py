import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

d = Path(tempfile.mkdtemp(dir=Path(__file__).parent))
print(d)
for name in [
    "arch",
    ".venv/bin",
    "build",
    "runs/mock/gen_0",
    "runs/mock/gen_1/samples",
]:
    (d / name).mkdir(parents=True)
shutil.copy("pipeline/arch/loop.sh", d / "arch")
c = d / "runs/mock/gen_1"
p = c.parent / "gen_0"
(p / "model.onnx").write_text("export A")
(p / "net.pt").write_text("model A")
(c.parent / "config.txt").write_text("INIT=A\nSEED=7\n")
(c / "samples/selfplay.json").write_text(
    json.dumps(
        dict(wall_seconds=1, turns=100, games=4, first_player_score=0.5)
    )
)
(c / "data.npz").touch()
py = d / ".venv/bin/python"
py.write_text(
    """#!/usr/bin/env python3
import os,sys,json,pathlib
a=sys.argv
if a[1]=='arch/sup.py':
 with open(a[a.index('--out')+1],'a') as f:
  print(json.dumps(dict(train_positions=90,val_positions=10,seconds=1,final=dict(value_mse=.5,policy_ce=1,top1=.7))),file=f)
 pathlib.Path(a[a.index('--models')+1],'net.tmp.pt').write_text('seed='+a[a.index('--seed')+1]+' parent='+pathlib.Path(a[a.index('--init')+1]).read_text())
 sys.exit(41 if os.getenv('FAIL')=='fit' else 0)
if a[1]=='arch/export.py':
 pathlib.Path(a[3]).write_text('export '+pathlib.Path(a[2]).read_text())
 sys.exit(42 if os.getenv('FAIL')=='export' else 0)
os.execv(sys.executable, [sys.executable, *a[1:]])
"""
)
py.chmod(0o755)
for fail in ["fit", "export", "none"]:
    r = subprocess.run(
        ["bash", "arch/loop.sh"],
        cwd=d,
        env=dict(
            os.environ, NAME="mock", GENS="1", FAIL=fail, INIT="B", SEED="9"
        ),
    )
    print(
        fail,
        r.returncode,
        [(f, (c / f).exists()) for f in ["net.pt", "model.onnx", "gen.done"]],
    )
print(
    (c / "model.onnx").read_text(),
    "config",
    (c.parent / "config.txt").read_text(),
)
# A crash after creation of test.json but before complete output/score logging
for m in ["x", "gen0"]:
    t = c / f"match_{m}"
    t.mkdir()
    (t / "test.json").write_text("{")
(c / "gen.done").rename(c / "prior_marker")
r = subprocess.run(
    ["bash", "arch/loop.sh"],
    cwd=d,
    env=dict(
        os.environ, NAME="mock", GENS="1", ANCHORS="x=missing", MATCH_EVERY="1"
    ),
)
print(
    "truncated match",
    r.returncode,
    (c / "gen.done").exists(),
    "matches",
    len((c.parent / "matches.tsv").read_text().splitlines()) - 1,
    "summaries",
    len((c.parent / "summary.tsv").read_text().splitlines()) - 1,
)
