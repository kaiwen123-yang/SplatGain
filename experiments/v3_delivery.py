"""Clocked mapper with an optional live RGB-D front end. References only after drain."""
import argparse
import json
from copy import copy
from pathlib import Path
from time import sleep, process_time, perf_counter
import resource

import numpy as np
import torch

from experiments.v3_bench import save, read, setup
from experiments.v3_learn_eval import load
from experiments.v3_map_seed import arrays, low, observation
from splatgain.seedmap import SeedMap
from splatgain.stream import read_frames, wide_match
from splatgain.odometry import Observation, Tracker
from splatgain.tiled import Tiled
from splatgain.v3.delivery import Publisher
from splatgain.v3.metrics import image_scores, motion_scores, pool, timing
from splatgain.v3.tum import pairs, poses, role, verify_track
from splatgain.v3_learn_data import packet, move, write


def run(a):
    setup()
    root = a.tum/('rgbd_dataset_freiburg'+a.scene)
    packets, _ = pairs(root)
    trace = verify_track(packets, read(a.track)) if a.track else {}
    tracker = Tracker() if a.live else None
    sensor = []
    if a.live:
        import cv2
        cv2.setRNGSeed(0)
    start_wall = perf_counter()
    if a.model:
        network, route, tokens = load(a.model, 'cuda')
        thin = copy(network)
        thin._modules = network._modules.copy()
        thin.blocks = network.blocks[:2]
        if len(network.blocks) < 3:
            raise ValueError('shallow exit requires a deeper checkpoint')
        torch.cuda.synchronize()
    consumer = Tiled('cuda')
    a.output.mkdir(parents=True, exist_ok=False)
    init_ms = 1000*(perf_counter()-start_wall)
    start_cpu = process_time()
    pub = Publisher(SeedMap(max_additions=3072))
    steps, last, frame_no = [], None, 0

    def tick(i):
        return 1000*(packets[i][0]-packets[0][0])

    def wait_until(t):
        slack = t-pub.now()
        if slack > 0:
            sleep(slack/1000)

    try:
        for i in range(0, len(packets), 1 if a.live else 8):
            if role(i, 40) != 'sensor':
                continue
            due = tick(i)
            wait_until(due)
            if a.live:
                from splatgain.real.sequence import Frame
                launched = pub.now()
                # Only wall-clock backlog may trigger admission control. Keep all
                # scheduled mapping packets and log each skipped tracking packet.
                if i % 8 and a.drop_late is not None and launched-due > a.drop_late:
                    sensor.append(dict(index=i, status='backlog_drop', accepted=0,
                                       backlog_ms=launched-due, latency_ms=pub.now()-due))
                    continue
                t, _, line = packets[i]
                f = next(read_frames([line], root))
                obs = Observation.from_rgbd(t, f.K, f.rgb, f.depth)
                pose, report = tracker.push(obs)
                status = report['status']
                if pose is None and tracker.reference is not None:
                    motion, _ = wide_match(tracker.reference, obs)
                    if motion is not None:
                        pose = tracker.pose @ np.linalg.inv(motion)
                        tracker.pose, tracker.reference, status = pose.copy(), obs, 'wide'
                if pose is not None:
                    trace[i] = pose
                sensor.append(dict(index=i, status=status, accepted=int(i in trace),
                                   backlog_ms=launched-due, latency_ms=pub.now()-due))
                if i % 8:
                    continue
            row = dict(index=i, due_ms=due, actual_ms=pub.now(), accepted=int(i in trace))
            steps.append(row)
            if i not in trace:
                continue
            full = Frame(f.uid, t, f.K, trace[i], f.rgb, f.depth) if a.live else observation(root, packets[i], trace[i])
            view = low(full, full.pose)
            before, memory = pub.begin(i)
            base = copy(before)
            base.update(view)
            pub.publish(i, base)
            row.update(base_ms=pub.now()-due, points=len(base.counts))
            if last is not None and a.model:
                deep = frame_no % a.every == 0
                model = network if deep else thin

                def refine(index=i, state=before, trial=base, old=last, now=view, mem=memory,
                           net=model, expires=due+a.budget):
                    x = move(packet(state, trial, now, old, sites=(tokens-1)//5), 'cuda')
                    with torch.no_grad():
                        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        y = net(x, tokens, route, state=mem)
                        stop.record()
                        edited, _, stats = write(trial, x, y)
                        stop.synchronize()
                    status = pub.claim(index, edited, y.memory, expires)
                    return dict(status=status, gpu_forward_ms=start.elapsed_time(stop), **stats)
                pub.submit('edit', i, due, refine, layers=len(model.blocks))
            last, frame_no = view, frame_no+1
            # Both arms dispatch the consumer at the same sensor-relative instant.
            wait_until(due+a.publish)
            def draw(m, K=full.K, T=full.pose, shape=full.size):
                image, _, stats = consumer(arrays(m), K, T, shape)
                if not np.isfinite(image[..., :3]).all():
                    raise ValueError('nonfinite consumer output')
                return dict(raster_ms=stats['total_ms'], raster_bytes=stats['device_bytes'])
            pub.render(due, draw)
            row['dispatch_ms'] = pub.now()-due
    finally:
        pub.finish()
        wall, cpu = pub.now(), process_time()-start_cpu
        save(a.output/'writes.csv', steps)
        save(a.output/'jobs.csv', pub.events)
        if sensor:
            save(a.output/'sensor.csv', sensor)
    events = [r for r in pub.events if r['kind']=='render']
    edits = [r for r in pub.events if r['kind']=='edit']
    latency = [r['available_ms']-r['due_ms'] for r in events if r['status']=='delivered']
    if not latency:
        raise ValueError('nothing delivered')
    summary = dict(scene=a.scene, method='geo' if a.model else 'base', budget_ms=a.budget,
                   publish_ms=a.publish, deep_every=a.every, init_ms=init_ms, wall_ms=wall, cpu_s=cpu,
                   rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   torch_peak_bytes=torch.cuda.max_memory_allocated(),
                   peak_raster_bytes=max(e.get('raster_bytes', 0) for e in events),
                   scheduled=len(steps), lost=sum(1-r['accepted'] for r in steps), requested=len(events),
                   rendered=len(latency), render_busy=len(events)-len(latency),
                   on_time=sum(x <= a.budget for x in latency), delivered_fps=1000*len(latency)/wall,
                   last_ms=pub.ready[-1][0]-tick(pub.ready[-1][1]),
                   last_lag_pairs=steps[-1]['index']-pub.ready[-1][1],
                   refined=sum(int(r[2]) for r in pub.ready), edit_attempts=len(edits),
                   **{k: sum(r['status']==k for r in edits) for k in ['committed', 'stale', 'expired', 'busy']},
                   **{k: v for k, v in timing(latency).items() if k!='fps'})
    if sensor:
        drop = sum(r['status']=='backlog_drop' for r in sensor)
        poses_only = [dict(rgb_time=packets[r['index']][0], status=r['status'],
                           T_wc=json.dumps(trace[r['index']].tolist()) if r['accepted'] else '')
                      for r in sensor]
        offline = motion_scores(poses_only, poses(root, [r['rgb_time'] for r in poses_only]))
        summary.update(sensor_attempts=len(sensor), sensor_accepted=len(trace),
                       sensor_dropped=drop, tracking_failed=len(sensor)-drop-len(trace),
                       ate_rmse_m=offline.get('ate_rmse_m',''), references=offline['matched'],
                       drop_late_ms=a.drop_late if a.drop_late is not None else '',
                       accepted_fps=1000*len(trace)/wall, stream_fps=1000*len(sensor)/wall,
                       max_backlog_ms=max(r['backlog_ms'] for r in sensor),
                       **{'handling_'+k: v for k, v in timing([r['latency_ms'] for r in sensor]).items() if k != 'fps'})
        if trace:
            summary.update({'tracked_'+k: v for k, v in timing(
                [r['latency_ms'] for r in sensor if r['accepted']]).items() if k != 'fps'})
        if a.check:
            expected = verify_track(packets, read(a.check))
            if set(trace) != set(expected):
                raise ValueError('different live success set')
            summary['pose_max_abs'] = max(float(abs(trace[i]-expected[i]).max()) for i in trace)
    truth = poses(root, [t for t, _, _ in packets])
    first = truth[packets[0][0]]
    queries = []
    for i, (t, _, _) in enumerate(packets):
        if role(i, 40) != 'query':
            continue
        active = pub.visible(tick(i))
        item = dict(index=i, status='no_delivery' if active is None else 'no_reference')
        if t in truth and active is not None:
            done, index, refined, m = active
            q = observation(root, packets[i], np.linalg.solve(first, truth[t]))
            im = consumer(arrays(m), q.K, q.pose, q.size)[0]
            item.update(status='ok', source=index, age_ms=tick(i)-tick(index),
                        ready_margin_ms=tick(i)-done, refined=int(refined), points=len(m.counts),
                        **image_scores(im[..., 5], im[..., :3], q))
        queries.append(item)
    save(a.output/'queries.csv', queries)
    summary.update(pool(queries))
    summary['no_delivery'] = sum(r['status'] == 'no_delivery' for r in queries)
    summary['no_reference'] = sum(r['status'] == 'no_reference' for r in queries)
    save(a.output/'summary.csv', [summary])
    print(summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', type=Path, required=True)
    p.add_argument('--scene', choices=['1_desk', '1_xyz'], required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--track', type=Path)
    mode.add_argument('--live', action='store_true')
    p.add_argument('--check', type=Path, help='offline pose parity after queue drain only')
    p.add_argument('--drop-late', type=float, help='log and skip ordinary sensor packets over this backlog (ms)')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path)
    p.add_argument('--every', type=int, default=5)
    p.add_argument('--publish', type=float, default=120.)
    p.add_argument('--budget', type=float, default=250.)
    args = p.parse_args()
    if args.drop_late is not None and (not args.live or args.check or args.drop_late < 0):
        p.error('clocked admission requires live tracking without a parity trace')
    if not 0 <= args.publish < args.budget or args.every <= 0:
        p.error('invalid deadline or cadence')
    run(args)
