"""Build an unmodified-algorithm, timestamp-logging GOFusion diagnostic binary.

Use only with the trusted local Ninja build of the pinned version. Does not
edit the source or the build tree. No external source or binaries are published.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import shlex
import shutil
import subprocess

REV = "9b20f36beeb2fa42d4a5fbaac394582c37e1af5f"
UNIT = "4d2b9a8d91b81755cacdab9f2ce368a7d1bc5f6d3ef24cbaecc9a09875c2cd11"
APP = "okvis2x_app_synchronous"


def instrument(text):
    def once(anchor, code):
        nonlocal text
        if text.count(anchor)!=1:
            raise ValueError("external source changed")
        text = text.replace(anchor, anchor+"\n"+code)
    once("integrated_with_gs = true;",
         'std::fprintf(stderr, "SG8 RETURN %llu %llu\\n", '
         '(unsigned long long) depthData.second.timeStamp.toNSec(), '
         '(unsigned long long) rgbData.second.timeStamp.toNSec());')
    once("diIntegration.stop();",
         'std::fprintf(stderr, "SG8 COUNT %llu %llu\\n", '
         '(unsigned long long) depthData.second.timeStamp.toNSec(), '
         '(unsigned long long) integration_counter_);')
    # Log just the queue entries explicitly removed in the shutdown path.
    line = "depthMeasurements_.PopBlocking(&depthMeasurement);"
    i = text.index(line, text.index("Dropping stale sensor queues at shutdown:"))+len(line)
    return '#include <cstdio>\n'+text[:i]+"""
            for (const auto& pairs : *depthMeasurement)
              for (const auto& packet : pairs.second)
                if (!packet.measurement.depthImage.empty())
                  std::fprintf(stderr, "SG8 DROP %llu 0\\n",
                      (unsigned long long) packet.timeStamp.toNSec());
""" + text[i:]


def drain(text):
    """Separate scheduling experiment. No synthetic data, extra poses or extra updates."""
    mark = "publicationQueue_.Shutdown();"
    if text.count(mark)!=1:
        raise ValueError("different shutdown path")
    return '#include <cstdio>\n'+text.replace(mark, """
  const auto pending_at_close = publicationQueue_.Size();
  int polls = 0;
  while (publicationQueue_.Size() && polls < 5000) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ++polls;
  }
  std::fprintf(stderr, "SG8 WAIT %llu %d %llu\\n",
               (unsigned long long) pending_at_close, polls,
               (unsigned long long) publicationQueue_.Size());
  """+mark)


def inclusive(text):
    # Only the RGB-D look-ahead within a blocking state update.
    line = "mapping_cam_it->second.front().timeStamp >= currentStateUpdate.timestamp"
    if text.count(line)!=1:
        raise ValueError("unexpected packet boundary")
    return text.replace(line,line.replace(">=",">"))


def build(install, target, wait=False, equal=False, *, patch=None):
    src = install/"src/GOFusion"
    folder = install/"build"
    unit = src/"okvis_multisensor_processing/src/SubmappingInterface.cpp"
    if (subprocess.check_output(["git","rev-parse","HEAD"],cwd=src,text=True).strip()!=REV or
        subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=src)
        or sha256(unit.read_bytes()).hexdigest()!=UNIT):
        raise ValueError("expected clean pinned external tree")
    if target.is_relative_to(src) or target.is_relative_to(folder):
        raise ValueError("use a separate working directory")
    target.mkdir(exist_ok=False, parents=True)
    commands = subprocess.check_output(["ninja","-t","commands",APP],cwd=folder,text=True).splitlines()
    compile_cmd, = [shlex.split(c) for c in commands if c.endswith(str(unit))]
    link = shlex.split(commands[-1])
    if link[:2]!=[":","&&"] or link[-2:]!=["&&",":"] or link[link.index("-o")+1]!=APP:
        raise ValueError("unexpected build recipe")
    link = link[2:-2]
    obj = target/"logged.o"
    copy = target/"logged.cpp"
    body = instrument(unit.read_text())
    if patch is not None:
        body = patch(body)
    copy.write_text(inclusive(body) if equal else body)
    for flag,new in (("-MF",target/"logged.d"),("-MT",obj),("-o",obj),("-c",copy)):
        compile_cmd[compile_cmd.index(flag)+1] = str(new)
    link[link.index("-o")+1] = str(target/APP)
    link.insert(link.index("-o"),str(obj))
    subprocess.run(compile_cmd,cwd=folder,check=True)
    if wait:
        other = unit.with_name("ThreadedSlam.cpp")
        if sha256(other.read_bytes()).hexdigest()!="c5388f3cd3b9d2924ef2b988cbf054d715b676734610e28af130442e4000db4d":
            raise ValueError("different publisher")
        cmd, = [shlex.split(c) for c in commands if c.endswith(str(other))]
        obj2 = target/"drain.o"
        copy2 = target/"drain.cpp"
        copy2.write_text(drain(other.read_text()))
        for flag,new in (("-MF",target/"drain.d"),("-MT",obj2),("-o",obj2),("-c",copy2)):
            cmd[cmd.index(flag)+1] = str(new)
        subprocess.run(cmd,cwd=folder,check=True)
        link.insert(link.index("-o"),str(obj2))
    subprocess.run(link,cwd=folder,check=True)
    shutil.copyfile(folder/"small_voc.yml.gz",target/"small_voc.yml.gz")
    print(sha256((target/APP).read_bytes()).hexdigest())


if __name__=="__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--install",type=Path,required=True)
    p.add_argument("--target",type=Path,required=True)
    p.add_argument("--drain",action="store_true")
    p.add_argument("--include-equal",action="store_true")
    a = p.parse_args()
    build(a.install.resolve(),a.target.resolve(),a.drain,a.include_equal)
