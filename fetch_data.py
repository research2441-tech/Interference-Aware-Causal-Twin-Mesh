"""
Helper to place the public datasets where the code expects them.

    python fetch_data.py            # tries every step, reports what is missing

1. Backbone topologies (SNDlib). The native-format files carry node coordinates,
   links and the demand matrix. Put them in data/ as <name>.txt, e.g.
   data/cost266.txt, data/germany50.txt, data/india35.txt, data/janos-us.txt,
   data/nobel-eu.txt, data/norway.txt. They can be downloaded from the SNDlib
   site (https://sndlib.put.poznan.pl/). If the `topohub` package is installed,
   this script also writes TopoHub node-link JSON files for any topology that
   has no native file; JSON files carry no demand matrix, so a gravity model is
   used for those (a warning is printed at run time).

2. Access traces. Clone the 5G dataset of Raca et al. into data/5g:
       git clone https://github.com/uccmisl/5Gdataset data/5g
   Every CSV below that folder is read; the folder names Driving/Static and
   Download are used to identify vehicular and file-transfer traces.
"""
import json
import os
import subprocess
import sys

TOPOLOGIES = ("cost266", "germany50", "india35", "janos-us", "nobel-eu", "norway")


def topologies(data_dir="data"):
    os.makedirs(data_dir, exist_ok=True)
    missing = [t for t in TOPOLOGIES if not os.path.exists(os.path.join(data_dir, t + ".txt"))]
    if not missing:
        print("[topology] all native SNDlib files present")
        return
    try:
        import topohub
    except ImportError:
        print("[topology] missing native files:", ", ".join(missing))
        print("           download them from https://sndlib.put.poznan.pl/ (native format) into data/,")
        print("           or `pip install topohub` and rerun to obtain JSON topologies without demands.")
        return
    for t in missing:
        path = os.path.join(data_dir, t + ".json")
        if os.path.exists(path):
            continue
        try:
            topo = topohub.get(f"sndlib/{t}", use_names=True)
            with open(path, "w") as f:
                json.dump(topo, f)
            print(f"[topology] wrote {path} from TopoHub (no demand matrix)")
        except Exception as exc:  # noqa: BLE001
            print(f"[topology] could not obtain {t} from TopoHub: {exc}")


def traces(data_dir="data"):
    target = os.path.join(data_dir, "5g")
    if os.path.isdir(target) and any(f.endswith(".csv") for _, _, fs in os.walk(target) for f in fs):
        print("[5g] traces present")
        return
    print("[5g] cloning https://github.com/uccmisl/5Gdataset ...")
    try:
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/uccmisl/5Gdataset", target],
                       check=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[5g] clone failed ({exc}); clone it manually into {target}")


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    topologies(d)
    traces(d)
