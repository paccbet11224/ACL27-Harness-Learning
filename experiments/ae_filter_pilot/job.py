"""Write exit status even when the caller disconnects."""
from datetime import datetime, timezone
import os
import subprocess
import sys
from common import ROOT, save

command = sys.argv[1]
assert command in ["validate", "smoke", "train", "test"]
folder = ROOT / "jobs" / (sys.argv[2] if len(sys.argv) > 2 else command)
folder.mkdir(parents=True, exist_ok=False)
save(folder / "started.json", dict(pid=os.getpid(), at=datetime.now(timezone.utc).isoformat()))
with (folder / "output.log").open("w") as log:
    process = subprocess.run([sys.executable, "-u", str(ROOT / "run_experiment.py"), command],
                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
save(folder / "finished.json", dict(exit_code=process.returncode, at=datetime.now(timezone.utc).isoformat()))
sys.exit(process.returncode)
