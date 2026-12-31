"""Read-only offline checks of the published map evidence, including negative controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
STATIC="""v7_cr_check v7_cr_map_check v8_check v8_cost_check v8_ray_check v8_examples_check
v8_isolate_check v8_stable_check v8_pose_check v8_film_check v8_tour_check v8_public_receipts
v8_balance_check v8_color_public_check v8_read_pixels_check v8_grid_balance_check v8_contrast_fit_check
v8_contrast_receipts v8_prefetch_replay_check v8_icl_input_check v8_icl_index_check
v9_office_input_check v9_office_build_check v9_partition_check v9_partition_receipts v9_movie_check""".split()
REGENERATE="""v8_paired v8_residual_check v8_transfer_check v8_opacity_check v8_range_check
v8_depth_check v8_joint_check v8_exchange_check v8_admit_check v8_factor_check v8_surface_check
v8_color_surface_check v8_color_clock_check v8_radiance_check v8_attention_check v8_icl_check
v8_icl_strong_check v8_reflow_check v8_grid_check v8_read_cost_check v8_composite_check v8_unranged_check
v8_real_grid_check v8_layers_check v8_support_check v8_contrast_check v8_context_clock_check
v8_address_check v8_prefetch_clock_check v9_witness_check v9_shifts_check v9_repose_check v9_strips_check
v9_peaks_check v9_motion_check v9_surface_check v9_partition_maps_check v9_office_account
v9_trim_check v9_movie_panels v9_certificate_check v9_joint_outcomes v9_recording_sensitivity v9_selection_limit v8_report""".split()


def programs(all_history=False,online=False):
    for mod in STATIC:
        yield ("-m","experiments."+mod)
    for mod in REGENERATE:
        yield ("-m","experiments."+mod,"--check")
    yield ("-m","experiments.v9_office_check","--sealed")
    yield ("-m","experiments.v9_clock_check","--native")
    for test in ("order","clock","clip","series"):
        if (ROOT/f"results/v9/{test}_summary.csv").is_file():
            yield ("-m",f"experiments.v9_{test}_check","--check")
    if (ROOT/"results/v9/shared_clip_summary.csv").is_file():
        yield ("-m","experiments.v9_clip_check","--shared","--check")
    if (ROOT/"docs/study/v8/facts.py").is_file():
        yield ("docs/study/v8/facts.py",)
    if (ROOT/"docs/study/v8/charts.py").is_file():
        yield ("docs/study/v8/charts.py","--check")
    if all_history:
        yield ("-m","experiments.v8_inventory","--check")
    if online:
        for mod in ("v8_public_receipts","v8_contrast_receipts","v9_partition_receipts"):
            yield ("-m","experiments."+mod,"--github")


def invoke(command):
    p=subprocess.run([sys.executable,"-B","-X","utf8",*command],cwd=ROOT,stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT,encoding="utf8",errors="replace")
    return " ".join(command),p.returncode,p.stdout


def main():
    if not __debug__:
        raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history",action="store_true",help="also scan the original b8bde65 Git objects")
    p.add_argument("--github",action="store_true",help="also read public Release metadata via GitHub CLI")
    p.add_argument("--jobs",type=int,choices=range(1,7),default=3)
    p.add_argument("--verbose",action="store_true")
    opt=p.parse_args()
    tasks=tuple(programs(opt.history,opt.github))
    assert len(tasks)==len(set(tasks))
    failures=[]
    with ThreadPoolExecutor(max_workers=opt.jobs)as pool:
        for label,exitcode,out in pool.map(invoke,tasks):
            if exitcode:
                failures.append(label)
                print(label,"FAILED",out[-1800:],flush=True)
            elif opt.verbose:
                print(label,"OK",flush=True)
    print("passed",len(tasks)-len(failures),"of",len(tasks))
    if failures:
        raise SystemExit(1)


if __name__=="__main__":
    main()
