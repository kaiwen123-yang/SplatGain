"""Read-only board inventory. Run on the actual host before any timing comparison."""
import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess


def read(path):
    try:
        return Path(path).read_text().strip("\x00\n ")
    except (OSError,UnicodeError):
        return None


def collect():
    model = read("/proc/device-tree/model") or read("/sys/firmware/devicetree/base/model")
    memory = {}
    for line in (read("/proc/meminfo") or "").splitlines():
        k = line.split(":")[0]
        if k in ("MemTotal","MemAvailable"):
            memory[k] = int(line.split()[1])
    nx = "orin nx" in (model or "").lower()
    data = dict(board_model=model,architecture=platform.machine(),os=platform.system(),
                is_orin_nx=nx,mem_kib=memory,tools={k:bool(shutil.which(k)) for k in
                ("nvpmodel","tegrastats","nvcc","g++")},power_mode=None,temperatures_C=[])
    data["tools"]["nvcc"] |= Path("/usr/local/cuda/bin/nvcc").is_file()
    if nx and data["tools"]["nvpmodel"]:
        try:
            r = subprocess.run(["nvpmodel","-q"],capture_output=True,text=True,timeout=5)
            if r.returncode==0:
                data["power_mode"] = r.stdout.strip()
        except (OSError,subprocess.TimeoutExpired):
            pass
    if nx:
        for zone in sorted(Path("/sys/class/thermal").glob("thermal_zone*")):
            value = read(zone/"temp")
            if value and value.lstrip("-").isdigit():
                data["temperatures_C"].append([read(zone/"type"),int(value)/1000])
    return data


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    data = collect()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x",encoding="utf8",newline="") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Orin NX detected" if data["is_orin_nx"] else "No verified Orin NX. Host diagnostics only.")
