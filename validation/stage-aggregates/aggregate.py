from pathlib import Path
import csv,hashlib,json,shutil,statistics
root=Path(r'C:\Users\krish\Documents\UT\ECE379K\finalproject')
src=root/'results/threads/20261201T035617492257Z';dst=root/'validation/stage-aggregates';dst.mkdir(exist_ok=True)
summary=list(csv.DictReader((src/'summary.csv').open()));samples=list(csv.DictReader((src/'samples.csv').open()))
assert len(summary)==10 and len(samples)==30
for name in ['summary.csv','samples.csv','environment.json']:shutil.copyfile(src/name,dst/name)
groups={}
for row in samples:groups.setdefault((row['backend'],int(row['threads'])),[]).append(row)
aggregates={}
for case,rows in sorted(groups.items()):
    assert len(rows)==3
    definitions={'features_matching_ms':['features_ms','matching_ms'],
        'homography_ms':['homography_ms'],'warp_wall_ms':['warp_ms'],
        'warp_device_ms':['warp_kernel_ms'],'gaussian_laplacian_ms':['gaussian_ms','laplacian_ms'],
        'blend_wall_ms':['blend_total_ms'],'pipeline_ms':['pipeline_ms'],'process_ms':['process_ms']}
    item={'backend':case[0],'threads':case[1],'runs':len(rows)}
    for label,keys in definitions.items():
        item[label]=statistics.median(sum(float(r[k]) for k in keys) for r in rows)
    item['pipeline_min_ms']=min(float(r['pipeline_ms']) for r in rows)
    item['pipeline_max_ms']=max(float(r['pipeline_ms']) for r in rows)
    aggregates[case]=item
with (dst/'aggregates.csv').open('w',newline='') as file:
    writer=csv.DictWriter(file,fieldnames=list(next(iter(aggregates.values()))));writer.writeheader();writer.writerows(aggregates.values())
reports={p.name:json.loads(p.read_text()) for p in sorted(src.glob('*.json')) if p.name!='environment.json'}
assert len(reports)==40
reference=next(iter(reports.values()))
for r in reports.values():assert (r['width'],r['height'],r['images'])==(reference['width'],reference['height'],reference['images'])
(dst/'runs.json').write_text(json.dumps(reports,indent=2)+'\n',newline='\n')
hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.glob('*.png'))}
equal={backend:len({v for k,v in hashes.items() if k.startswith(backend+'-')})==1 for backend in ['cpu','cuda']}
(dst/'output-hashes.json').write_text(json.dumps({'sha256':hashes,'identical_across_threads_per_backend':equal},indent=2)+'\n',newline='\n')
def stage_table(cpu_threads,gpu_threads):
    a,b,g=(aggregates[case] for case in [('cpu',1),('cpu',cpu_threads),('cuda',gpu_threads)])
    lines=[]
    for name,key,device in [('Feature detection + matching','features_matching_ms',False),
        ('Homography + overlap graph','homography_ms',False),('Image warp','warp_wall_ms',True),
        ('Gaussian + Laplacian pyramids','gaussian_laplacian_ms',True)]:
        one,multi=a[key],b[key]
        if device:
            value=g['warp_device_ms'] if key=='warp_wall_ms' else g[key]
            lines.append(f'| {name} | {one:.2f} | {multi:.2f} | {value:.2f} | {one/multi:.2f}x | {one/value:.2f}x | {multi/value:.2f}x |')
        else:
            speed=f'{one/multi:.2f}x' if key!='homography_ms' else 'Serial'
            lines.append(f'| {name} | {one:.2f} | {multi:.2f} | CPU stage | {speed} | N/A | N/A |')
    return '\n'.join(lines)
best={backend:min((a for (b,n),a in aggregates.items() if b==backend),key=lambda a:a['pipeline_ms']) for backend in ['cpu','cuda']}
counts=sorted({n for b,n in aggregates})
sweep='\n'.join(f"| {n} | {aggregates['cpu',n]['pipeline_ms']/1000:.3f} | {aggregates['cuda',n]['pipeline_ms']/1000:.3f} |" for n in counts)
stage8=stage_table(8,8);stage_best=stage_table(best['cpu']['threads'],best['cuda']['threads'])
notes=[]
for backend in ['cpu','cuda']:
    b=best[backend];eight=aggregates[backend,8]
    notes.append(f"- {backend.upper()}: lowest observed pipeline median at {b['threads']} workers, {b['pipeline_ms']/1000:.3f} s; {(1-b['pipeline_ms']/eight['pipeline_ms'])*100:.1f}% lower time than 8 workers. Its three-sample range was {b['pipeline_min_ms']/1000:.3f}..{b['pipeline_max_ms']/1000:.3f} s.")
wall=[]
for n in [8,best['cpu']['threads']]:
    cpu=aggregates['cpu',n]
    for ng in [8,best['cuda']['threads']]:
        gpu=aggregates['cuda',ng]
        wall.append(f"| CPU{n} / CUDA host{ng} | {cpu['warp_wall_ms']:.2f} | {gpu['warp_wall_ms']:.2f} | {cpu['warp_wall_ms']/gpu['warp_wall_ms']:.2f}x | {cpu['blend_wall_ms']:.2f} | {gpu['blend_wall_ms']:.2f} | {cpu['blend_wall_ms']/gpu['blend_wall_ms']:.2f}x |")
wall='\n'.join(dict.fromkeys(wall))
text=f'''# Aggregate stage speedups and focused thread sweep

Current code: `fa6bdce` on local `final`, measured November 30, 2026 (America/Chicago).
Core Ultra 9 185H, 16 physical cores / 22 logical processors, RTX 4050 Laptop GPU,
WSL. The same CUDA-enabled release executable runs all CPU and CUDA cases. Portable
release flags, native tuning OFF. CPU modes perform no GPU work.

Six upright 1200x1600 tower PNGs: 0298 (anchor), 0297, 0299, 0300, 0302, 0305.
Six pyramid levels, 1800 features, 2483x3420 output. One warmup per case and three
measured samples, shuffled by round with seed 379. OS scheduling, no affinity or
controlled thermal state. All 40 registrations agreed exactly. Last-run PNGs
were identical across worker counts within CPU: {equal['cpu']}; CUDA: {equal['cuda']}.

Aggregates are formed by adding their component times **within each run**, then
taking the median. They are not sums of independently reported medians.

## Stage comparison using eight CPU workers

All times in milliseconds. CPU values are stage wall time. GPU values for warp
and pyramids are CUDA-event device-phase time, excluding host setup, allocation,
layout/transfer work and CPU validation. CPU stages include their internal
allocation/validation overhead, so these ratios are not pure arithmetic-only
comparisons. Feature detection/matching and homography have no GPU implementation.
The CUDA path runs those on the CPU with its requested worker count.

| Aggregate | CPU1 ms | CPU8 ms | GPU device ms | CPU8 vs CPU1 | GPU vs CPU1 | GPU vs CPU8 |
|---|---:|---:|---:|---:|---:|---:|
{stage8}

Gaussian/Laplacian includes A/B/mask Gaussian reductions and A/B Laplacian bands,
summed across five blends; weighting and reconstruction are excluded. Warp sums
six image warps. Homography timing also includes connecting the overlap graph and
remains serial. Small differences in homography timing are run-to-run variation.

## Thread sweep

CPU worker count is a limit: small passes use fewer workers. It does not change
CUDA block/grid dimensions. Pipeline times below exclude image I/O; the raw
records also include process/file I/O times.

| CPU worker limit | CPU pipeline (s) | CUDA pipeline (s) |
|---|---:|---:|
{sweep}

{chr(10).join(notes)}

These are observed medians, not a statistically established universal optimum.
There are only three samples per case; nearby counts can overlap in runtime.
No source default was changed. The single-thread control was repeated as part
of this sweep rather than borrowed from an earlier benchmark session.

## Stage comparison at the lowest observed pipeline medians

CPU uses {best['cpu']['threads']} workers; CUDA host work uses {best['cuda']['threads']} workers.

| Aggregate | CPU1 ms | CPU multithread ms | GPU device ms | CPU MT vs CPU1 | GPU vs CPU1 | GPU vs CPU MT |
|---|---:|---:|---:|---:|---:|---:|
{stage_best}

## Complete operation timing, including backend overhead

The device-phase speedups above must not be presented as complete warp/blend
speedups. Full warp includes validation, allocation and transfers. Full blend
includes pyramids, weighting, reconstruction, validation, allocation, layout
conversion and transfers; it cannot be attributed solely to Gaussian/Laplacian.

| Worker configuration | CPU warp ms | CUDA warp wall ms | Warp speedup | CPU whole blend ms | CUDA whole blend ms | Blend speedup |
|---|---:|---:|---:|---:|---:|---:|
{wall}

## Evidence and reproduction

`aggregates.csv` contains per-run-aggregate medians for every case;
`summary.csv` has original phase medians/min/max, `samples.csv` every measured
sample, `runs.json` all 40 reports. `environment.json` includes exact commands,
run ordering, hardware/build information and source/input/executable hashes.
`output-hashes.json` records last-run output PNG equality across thread counts.

```sh
make thread_sweep SWEEP_THREADS="1 8 12 16 22" LEVELS=6 FEATURES=1800 RUNS=3 IMAGES="data/tower/preview/IMG_0298.png data/tower/preview/IMG_0297.png data/tower/preview/IMG_0299.png data/tower/preview/IMG_0300.png data/tower/preview/IMG_0302.png data/tower/preview/IMG_0305.png"
```

Input provenance/preparation is under `validation/tower-six/`. Local PNGs and raw
reports are in `{src.relative_to(root).as_posix()}/`. No code changes or new
correctness-test claims were needed for this benchmark-only task. Nothing pushed.
'''
(dst/'README.md').write_text(text,newline='\n')
shutil.copyfile(Path(__file__),dst/'aggregate.py')
p=root/'VALIDATION.md';s=p.read_text();s+='\n## Current aggregate stages and thread sweep\n\n[validation/stage-aggregates/README.md](validation/stage-aggregates/README.md)\nrecords per-run aggregate medians and the completed focused 1/8/12/16/22-worker\nsweep on the current GPU-layout-optimized code, including complete operation\ntimings and raw samples.\n';p.write_text(s,newline='\n')
print('EIGHT-WORKER STAGES\n'+stage8+'\n\nSWEEP\n'+sweep+'\n\n'+'\n'.join(notes)+'\n\nBEST STAGES\n'+stage_best+'\n\nWALL\n'+wall)
