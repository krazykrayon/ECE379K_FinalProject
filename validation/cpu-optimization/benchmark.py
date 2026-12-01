from pathlib import Path
import csv,hashlib,json,random,statistics,subprocess,sys,time
from datetime import datetime,timezone
sys.path.insert(0,str(Path.cwd()/'tools'))
from benchmark import capture

root=Path.cwd()
bins={'before':root/'build/optimization-baseline/stitcher','after':root/'build-cuda/stitcher'}
images=[root/f'data/tower/preview/IMG_{n}.png' for n in ['0298','0297','0299','0300','0302','0305']]
out=root/'results/cpu-optimization'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
out.mkdir(parents=True)
metadata={'time_utc':datetime.now(timezone.utc).isoformat(),'baseline_source_revision':'24bbf4c',
    'optimized_git':capture(['git','rev-parse','HEAD']),'working_tree':capture(['git','status','--short']),
    'binary_sha256':{k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in bins.items()},
    'build_caches':{k:(p.parent/'CMakeCache.txt').read_text() for k,p in bins.items()},
    'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
    'cpu':capture(['lscpu']),'gpu':capture(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv']),
    'warmups_per_case':1,'measured_rounds':3,'seed':379,'native_tuning':False,
    'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for pattern in ['src/*.cpp','gpu/*','include/stitch/*.hpp'] for p in root.glob(pattern) if p.is_file()},
    'commands':[],'png_sha256':{}}
cases=[(version,mode,backend,threads) for version in bins for mode,backend,threads in [('cpu1','cpu',1),('cpu8','cpu',8),('cuda8','cuda',8)]]
rng=random.Random(379);rows=[];reference=None
try:
    for round_index in range(4):
        order=cases.copy();rng.shuffle(order)
        for version,mode,backend,threads in order:
            label=f'{version}-{mode}';run='warmup' if round_index==0 else str(round_index)
            image_path=out/f'{label}.png';report_path=out/f'{label}-{run}.json'
            command=[str(bins[version]),'stitch',str(image_path),*map(str,images),'--backend',backend,'--threads',str(threads),'--levels','6','--features','1800','--report',str(report_path)]
            start=time.perf_counter();result=subprocess.run(command,capture_output=True,text=True,timeout=600)
            wall=(time.perf_counter()-start)*1000
            metadata['commands'].append({'round':round_index,'command':command,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
            if result.returncode:raise RuntimeError(result.stderr)
            report=json.loads(report_path.read_text());geometry=(report['width'],report['height'],report['images'])
            if reference is None:reference=geometry
            if geometry!=reference:raise RuntimeError('Registration differs: '+label)
            metadata['png_sha256'][f'{label}-{run}']=hashlib.sha256(image_path.read_bytes()).hexdigest()
            print(f'{run:>6} {label:>12}: {report["timings_ms"]["pipeline"]:.2f} ms',flush=True)
            if round_index:
                row={'version':version,'mode':mode,'backend':backend,'threads':threads,'round':round_index,'process_ms':wall,**{k+'_ms':v for k,v in report['timings_ms'].items()}}
                rows.append(row)
                fresh=not(out/'samples.csv').exists()
                with (out/'samples.csv').open('a',newline='') as file:
                    writer=csv.DictWriter(file,fieldnames=list(row))
                    if fresh:writer.writeheader()
                    writer.writerow(row)
    summary=[]
    for version,mode,backend,threads in cases:
        group=[r for r in rows if r['version']==version and r['mode']==mode]
        row={'version':version,'mode':mode,'backend':backend,'threads':threads,'runs':len(group)}
        for key in group[0]:
            if key.endswith('_ms'):row[key]=statistics.median(r[key] for r in group)
        row['pipeline_min_ms']=min(r['pipeline_ms'] for r in group);row['pipeline_max_ms']=max(r['pipeline_ms'] for r in group)
        summary.append(row)
    with (out/'summary.csv').open('x',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    metadata['same_png_per_backend']={backend:len({v for k,v in metadata['png_sha256'].items() if ('cuda8' in k)==(backend=='cuda')})==1 for backend in ['cpu','cuda']}
    print('SUMMARY',out/'summary.csv',flush=True)
    for row in summary:print(row['version'],row['mode'],round(row['pipeline_ms'],2),flush=True)
finally:
    (out/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
