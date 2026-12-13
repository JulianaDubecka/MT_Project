"""Explore exact TrustMark recovery as the original perspective warp is weakened.

Later additional experiment: perspective only at 1% to 10%, plus a clean control.
Uses matching saved watermarked PNGs when available, otherwise embeds the same
payloads again. No training, inverse warp, rotation search or decoder adaptation.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import certifi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm
from trustmark import TrustMark

ROOT = Path(__file__).resolve().parent
MODELS = {'C': 'TrustMark_C_Compact_ResNet18', 'Q': 'TrustMark_Q_Balanced_ResNet50'}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def perspective(image, amount):
    """Same corner mapping, bicubic interpolation and black borders as Final."""
    if amount == 0:
        return image.copy()
    w, h = image.size
    src = [(0, 0), (w-1, 0), (w-1, h-1), (0, h-1)]
    dst = [(amount*(w-1), amount*(h-1)), ((1-amount)*(w-1), 0),
           (w-1, h-1), (0, (1-amount)*(h-1))]
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]])
        rhs.extend([u, v])
    coefficients = np.linalg.solve(np.asarray(rows), np.asarray(rhs))
    return image.transform(image.size, Image.Transform.PERSPECTIVE, coefficients,
                           Image.Resampling.BICUBIC, fillcolor=(0,0,0))


def quality(reference, candidate):
    """Full frame RGB PSNR and Gaussian-window SSIM, no perspective reversal."""
    a, b = np.asarray(reference), np.asarray(candidate)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError('Quality inputs must be RGB images of equal size.')
    mse = float(np.square(a.astype(np.float64)-b.astype(np.float64)).mean())
    x = torch.from_numpy(a.astype(np.float64)).permute(2,0,1)[None]
    y = torch.from_numpy(b.astype(np.float64)).permute(2,0,1)[None]
    values = torch.cat([x,y,x*x,y*y,x*y], dim=1)
    axis = torch.arange(-5,6,dtype=torch.float64)
    g = torch.exp(-(axis*axis)/(2*1.5**2)); g /= g.sum()
    moments = torch.nn.functional.conv2d(values,g.reshape(1,1,1,11).expand(15,1,1,11),groups=15)
    moments = torch.nn.functional.conv2d(moments,g.reshape(1,1,11,1).expand(15,1,11,1),groups=15)
    ux,uy,ex2,ey2,exy = torch.chunk(moments,5,dim=1)
    vx = (ex2-ux*ux).clamp(min=0); vy = (ey2-uy*uy).clamp(min=0)
    covariance = exy-ux*uy
    c1,c2 = (0.01*255)**2,(0.03*255)**2
    score = ((2*ux*uy+c1)*(2*covariance+c2))/((ux*ux+uy*uy+c1)*(vx+vy+c2))
    return {'psnr_db': None if mse == 0 else float(10*math.log10(255**2/mse)),
            'psnr_infinite': mse == 0, 'ssim': float(score.mean())}


def wilson(successes, n):
    z = 1.959963984540054; p = successes/n; d = 1+z*z/n
    mid = (p+z*z/(2*n))/d
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return min(p,max(0,mid-half)), max(p,min(1,mid+half))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def decode(model, image, target, message, device):
    prepared = model.get_the_image_for_processing(image).resize(
        (model.model_resolution_dec,)*2, Image.Resampling.BILINEAR)
    tensor = to_tensor(prepared).unsqueeze(0).to(device)*2-1
    with torch.inference_mode():
        bits = (model.decoder.decoder(tensor)>0).cpu().numpy()
    payload, accepted, schema = model.ecc.decode_bitstream(bits, MODE='binary')[0]
    errors = int(np.count_nonzero(bits[0] != target))
    exact = bool(accepted) and payload == message
    return {'exact_message': int(exact), 'ecc_accepted': int(bool(accepted)),
            'wrong_accepted_message': int(bool(accepted) and not exact),
            'bit_errors': errors, 'bit_accuracy': 1-errors/100, 'ber': errors/100,
            'exact_codeword': int(errors == 0)}, (payload, accepted, schema)


def basic_summary(records, strengths):
    rows = []
    clean = {r['image']:next(m['exact_message'] for m in r['measurements'] if m['fraction'] == 0) for r in records}
    clean_successes = sum(clean.values())
    for strength in strengths:
        selected = [next(m for m in r['measurements'] if m['fraction'] == strength) for r in records]
        successes = sum(m['exact_message'] for m in selected)
        low, high = wilson(successes, len(selected))
        finite = [m['psnr_db'] for m in selected if m['psnr_db'] is not None]
        conditional = sum(m['exact_message'] for m in selected if clean[m['image']])
        rows.append({'fraction': strength, 'corner_offset_percent': round(100*strength,6),
                     'max_coordinate_offset_pixels_512': 511*strength,
                     'images': len(selected), 'successes': successes, 'failures': len(selected)-successes,
                     'recovery_rate': successes/len(selected), 'recovery_ci95_low': low, 'recovery_ci95_high': high,
                     'clean_successes': clean_successes,
                     'recovery_among_clean_successes': conditional/clean_successes if clean_successes else None,
                     'mean_bit_accuracy': float(np.mean([m['bit_accuracy'] for m in selected])),
                     'mean_ber': float(np.mean([m['ber'] for m in selected])),
                     'ecc_acceptances': sum(m['ecc_accepted'] for m in selected),
                     'wrong_accepted_messages': sum(m['wrong_accepted_message'] for m in selected),
                     'exact_codeword_rate': float(np.mean([m['exact_codeword'] for m in selected])),
                     'mean_finite_psnr_db': float(np.mean(finite)) if finite else None,
                     'infinite_psnr_count': len(selected)-len(finite),
                     'mean_ssim': float(np.mean([m['ssim'] for m in selected]))})
    return rows


def report(run, name, records, strengths, elapsed):
    rows = summarize(records, strengths)
    write_csv(run/'per_image_metrics.csv', [m for r in records for m in r['measurements']])
    write_csv(run/'strength_summary.csv', rows)
    graphs = run/'graphs'; graphs.mkdir(exist_ok=True)
    ascending = list(reversed(rows)); x = [r['corner_offset_percent'] for r in ascending]
    fig, ax = plt.subplots(figsize=(9,5))
    rate = np.array([r['recovery_rate'] for r in ascending])*100
    low = np.array([r['recovery_ci95_low'] for r in ascending])*100
    high = np.array([r['recovery_ci95_high'] for r in ascending])*100
    ax.errorbar(x,rate,yerr=[rate-low,high-rate],marker='o',capsize=3,label='Exact useful message recovery (95% Wilson CI)')
    ax.set(xlabel='Perspective corner offset (%) — 0 = clean',ylabel='Successful recovery (%)',ylim=(-3,103),title=name+' — perspective only')
    ax.grid(alpha=.25); ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(graphs/'01_recovery_vs_perspective.png',dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(9,5))
    ax.plot(x,[100*r['mean_bit_accuracy'] for r in ascending],marker='o',label='Raw bit accuracy')
    ax.plot(x,[100*r['mean_ber'] for r in ascending],marker='s',label='Raw bit error rate (BER)')
    ax.axhline(50,color='gray',linestyle=':',label='50% bit accuracy reference')
    ax.set(xlabel='Perspective corner offset (%)',ylabel='Coded bits (%)',ylim=(0,103),title=name+' — 100 raw coded bits')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(graphs/'02_bit_accuracy_and_ber.png',dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(11,4))
    axes[0].plot(x,[r['mean_finite_psnr_db'] for r in ascending],marker='o')
    axes[0].set(ylabel='Mean finite PSNR (dB)',title='Infinite clean PSNR omitted')
    axes[1].plot(x,[r['mean_ssim'] for r in ascending],marker='o'); axes[1].set(ylabel='Mean SSIM')
    for ax in axes:ax.set_xlabel('Perspective corner offset (%)');ax.grid(alpha=.25)
    fig.suptitle('Actual warped pixels vs clean watermarked reference — no reversal');fig.tight_layout()
    fig.savefig(graphs/'03_transformation_quality.png',dpi=160);plt.close(fig)
    first = records[0]; cols = 4; lines = math.ceil(len(strengths)/cols)
    fig, axes = plt.subplots(lines,cols,figsize=(12,3*lines),squeeze=False)
    for ax in axes.flat:ax.axis('off')
    for ax,m in zip(axes.flat,first['measurements']):
        label = str(m['fraction']).replace('.','p')
        with Image.open(run/'examples'/first['image'].replace('.jpg','')/f'perspective_{label}.png') as im:ax.imshow(im)
        ax.set_title(f"{100*m['fraction']:g}% | recovered: {'yes' if m['exact_message'] else 'no'}\nbits: {100*m['bit_accuracy']:.1f}%",fontsize=9)
    fig.suptitle('Example source '+first['image']);fig.tight_layout()
    fig.savefig(graphs/'04_perspective_examples.png',dpi=140);plt.close(fig)
    lines = [f'# {name}: additional perspective experiment', '',
             f'{len(records)} fixed COCO validation images; {len(strengths)} strengths; perspective only.',
             'The same clean watermarked image starts every transformation. No downscaling/JPEG or inverse warp.',
             'Success means ECC accepts AND the full original 61 bit useful message is recovered.', '',
             '| Corner offset | Successful messages | Recovery | Raw bit accuracy |',
             '| ---: | ---: | ---: | ---: |']
    for r in rows:
        lines.append(f"| {r['corner_offset_percent']:g}% | {r['successes']}/{r['images']} | {100*r['recovery_rate']:.1f}% | {100*r['mean_bit_accuracy']:.2f}% |")
    lines += ['', '## Largest tested nonzero offset meeting each observed recovery level', '']
    for threshold,label in [(None,'At least one exact recovery'),(.5,'At least 50% exact recovery'),(.9,'At least 90% exact recovery')]:
        passing=[r for r in rows if r['fraction']>0 and (r['successes']>0 if threshold is None else r['recovery_rate']>=threshold)]
        lines.append(f"- {label}: {max(r['corner_offset_percent'] for r in passing):g}%." if passing else f'- {label}: no tested nonzero strength met this level.')
    lines += ['', 'This later additional experiment is separate from the main 20 condition study; it does not establish a universal cutoff.',
              'Recovery need not be monotonic per image. The transition can lie between tested offsets.',
              'Sample results do not establish performance on untested images or other warp patterns.',
              'The CSV includes Wilson intervals and recovery conditional on clean message recovery.',
              'Raw bit accuracy is measured on all 100 coded bits before ECC. ECC acceptance alone is not success.',
              f'Elapsed for this invocation: {elapsed:.1f} seconds. Cached records keep their earlier timings.', '']
    (run/'RESULTS.md').write_text('\n'.join(lines))
    print('\n'+name+' — perspective only')
    print('Offset %  Exact recovered   Recovery %   Raw bits %')
    for r in rows:print(f"{r['corner_offset_percent']:8g}  {r['successes']:5}/{r['images']:<5}    {100*r['recovery_rate']:8.1f}     {100*r['mean_bit_accuracy']:8.2f}")
    print('Report generated for '+name,flush=True)
    return rows



def summarize(records, strengths):
    rows = basic_summary(records, strengths)
    rng = np.random.default_rng(20261111)
    for row in rows:
        values = np.asarray([next(m['bit_accuracy'] for m in r['measurements'] if m['fraction'] == row['fraction']) for r in records])
        means = [float(values[rng.integers(len(values), size=len(values))].mean()) for _ in range(1000)]
        row['bit_accuracy_ci95_low'], row['bit_accuracy_ci95_high'] = [float(v) for v in np.quantile(means,[.025,.975])]
    return rows


def repository_root():
    for parent in ROOT.parents:
        if (parent/'PROJECT_METADATA.json').is_file():
            return parent
        candidate = parent/'GitHub_upload'/'MT_Project'
        if (candidate/'PROJECT_METADATA.json').is_file():
            return candidate
    raise FileNotFoundError('Keep this additional experiment in MT_Project/additional_experiments/perspective_strength, or beside the original local study.')


def input_directory(repo):
    # Existing local COCO images are reused, but no private path is required.
    candidates = [repo/'data/coco'] + [p/'data/coco' for p in repo.parents]
    for folder in candidates:
        if len(list((folder/'val2017').glob('*.jpg'))) == 5000:
            return folder/'val2017'
    import importlib.util
    spec = importlib.util.spec_from_file_location('additional_coco_download',repo/MODELS['C']/'experiment_utils.py')
    helper = importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    return helper.download_coco(repo/'data/coco')


def cached_watermarks(repo, name, reference_config, checkpoint_hashes):
    # Optional speedup. Fresh checkouts do not need the author's earlier caches.
    candidates = [repo/name/'outputs'/reference_config['run_name']]
    candidates += [p/'Final'/name/'outputs'/reference_config['run_name'] for p in repo.parents]
    for folder in candidates:
        if not (folder/'config.json').is_file() or not (folder/'checkpoint_hashes.json').is_file():
            continue
        cfg = json.loads((folder/'config.json').read_text())
        keys = ['seed','model_type','model_full_name','quality_method']
        if all(cfg.get(k) == reference_config.get(k) for k in keys) and json.loads((folder/'checkpoint_hashes.json').read_text()) == checkpoint_hashes:
            return folder
    return None


def comparison(report_root, summaries):
    if len(summaries) < 2:
        return
    folder = report_root/'comparison';folder.mkdir(exist_ok=True)
    combined = [{'model':kind,**row} for kind,rows in summaries.items() for row in rows]
    write_csv(folder/'model_comparison.csv',combined)
    for metric,label,filename in [('recovery_rate','Exact useful message recovery (%)','01_recovery_C_vs_Q.png'),('mean_bit_accuracy','Raw bit accuracy (%)','02_bit_accuracy_C_vs_Q.png')]:
        fig,ax = plt.subplots(figsize=(9,5))
        for kind,rows in summaries.items():
            ordered = list(reversed(rows))
            ax.plot([r['corner_offset_percent'] for r in ordered],[100*r[metric] for r in ordered],marker='o',label=MODELS[kind])
        ax.set(xlabel='Perspective corner offset (%)',ylabel=label,ylim=(-3,103),title='Additional perspective experiment: same COCO images')
        ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(folder/filename,dpi=160);plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'perspective_strength_config.json')
    parser.add_argument('--limit',type=int,help='Small validation run, stored separately from the full experiment.')
    parser.add_argument('--no-main-cache',action='store_true',help='Regenerate watermarks to verify fresh checkout execution.')
    args = parser.parse_args(argv)
    cfg = json.loads(args.config.read_text())
    if args.limit is not None:
        if not 1 <= args.limit <= 5000:parser.error('--limit must be between 1 and 5000')
        cfg['image_limit'] = args.limit
        cfg['run_name'] += f'_test{args.limit}'
    if args.no_main_cache:cfg['run_name'] += '_regenerated'
    if cfg['models'] != ['C','Q'] or cfg['seed'] != 20261111:
        raise ValueError('This additional experiment requires C and Q and the main seed 20261111.')
    strengths = cfg['perspective_fractions']
    if strengths != [i/100 for i in range(10,0,-1)]+[0.0]:
        raise ValueError('Expected 10%, 9%, ..., 1%, and 0% as the clean control.')
    repo = repository_root()
    dataset = input_directory(repo)
    paths = sorted(dataset.glob('*.jpg'))
    if len(paths) != 5000:raise RuntimeError('Expected all 5000 COCO validation images.')
    limit = 5000 if cfg['image_limit'] is None else cfg['image_limit']
    if not isinstance(limit,int) or not 1 <= limit <= 5000:raise ValueError('image_limit must be null or between 1 and 5000.')
    paths = paths[:limit]
    os.environ.setdefault('SSL_CERT_FILE',certifi.where())
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    def sync():
        if device == 'mps':torch.mps.synchronize()
    print(f'ADDITIONAL EXPERIMENT: C and Q; {len(paths)} identical COCO images per model; 1% to 10% plus clean; {device}.',flush=True)
    run_id = cfg['run_name']+f'_n{len(paths)}'
    work_root = ROOT/'outputs'/run_id
    report_root = ROOT/'results'/run_id
    summaries = {}
    import trustmark
    artifacts = Path(trustmark.__file__).parent/'models'
    for kind in cfg['models']:
        start = time.perf_counter();name = MODELS[kind]
        reference = repo/name/'results'/f'{name}_COCO_val2017'
        reference_config = json.loads((reference/'config.json').read_text())
        reference_manifest = {r['image']:r['source_sha256'] for r in json.loads((reference/'manifest.json').read_text())}
        if sorted(reference_manifest) != sorted(p.name for p in dataset.glob('*.jpg')):
            raise RuntimeError('Image IDs differ from the main experiment.')
        if reference_config['seed'] != cfg['seed'] or reference_config['model_type'] != kind:
            raise RuntimeError('Reference model or seed mismatch.')
        old_endpoints = {}
        with (reference/'per_image_metrics.csv').open() as stream:
            for row in csv.DictReader(stream):
                if row['condition'] in ['clean','perspective_only']:
                    old_endpoints[(row['image'],row['condition'])] = (int(row['exact_message']),int(row['bit_errors']))
        model = TrustMark(model_type=kind,device=device,use_ECC=True,encoding_type=TrustMark.Encoding.BCH_5,loadRemover=False)
        if model.encoder is None or model.decoder is None:raise RuntimeError('Model loading failed.')
        checkpoints = {f:sha256(artifacts/f) for f in [f'trustmark_{kind}.yaml',f'encoder_{kind}.ckpt',f'decoder_{kind}.ckpt']}
        if checkpoints != json.loads((reference/'checkpoint_hashes.json').read_text()):
            raise RuntimeError('Checkpoint files differ from the main experiment.')
        previous = None if args.no_main_cache else cached_watermarks(repo,name,reference_config,checkpoints)
        environment = {'python':platform.python_version(),'platform':platform.platform(),'device':device,
                       'cpu_threads_observed':torch.get_num_threads(),
                       'packages':{p:version(p) for p in ['trustmark','torch','torchvision','numpy','Pillow','matplotlib','certifi']},
                       'checkpoints':checkpoints,'script_sha256':sha256(Path(__file__)),
                       'main_reference_manifest_sha256':sha256(reference/'manifest.json'),
                       'watermarks':'reused matching saved main run' if previous else 'regenerated with main settings',
                       'note':'The completed main runs used four CPU threads. Current scripts use PyTorch defaults; no explicit resource limits are set.'}
        manifest = []
        for path in paths:
            digest = sha256(path)
            if digest != reference_manifest[path.name]:raise RuntimeError('Source image content changed: '+path.name)
            item = {'image':path.name,'source_sha256':digest}
            if previous:
                item['watermarked_sha256'] = sha256(previous/'watermarked'/f'{path.stem}.png')
                item['completed_record_sha256'] = sha256(previous/'per_image_cache'/f'{path.stem}.json')
            manifest.append(item)
        signature = hashlib.sha256(json.dumps({'config':cfg,'model':kind,'environment':environment,'manifest':manifest},sort_keys=True).encode()).hexdigest()
        run = work_root/kind;run.mkdir(parents=True,exist_ok=True)
        cache = run/'cache';cache.mkdir(exist_ok=True)
        if (run/'provenance.json').exists() and json.loads((run/'provenance.json').read_text())['signature'] != signature:
            raise RuntimeError('Run provenance changed. Use a new run_name.')
        save_json(run/'provenance.json',{'signature':signature,'environment':environment})
        save_json(run/'config.json',cfg);save_json(run/'manifest.json',manifest)
        shutil.copyfile(Path(__file__),run/'run_perspective_strength_study.py')
        records = []
        for index,path in enumerate(tqdm(paths,desc=f'{kind}: additional perspective')):
            saved = cache/f'{path.stem}.json'
            if saved.exists():
                rec = json.loads(saved.read_text())
                if rec['signature'] != signature:raise RuntimeError('Cache provenance mismatch.')
                records.append(rec);continue
            rng = random.Random(f"{cfg['seed']}:{path.name}:payload")
            message = ''.join(str(rng.randrange(2)) for _ in range(model.schemaCapacity()))
            if len(message) != 61:raise RuntimeError('Expected the main 61 bit payload.')
            with Image.open(path) as im:cover=ImageOps.fit(ImageOps.exif_transpose(im).convert('RGB'),(512,512),Image.Resampling.LANCZOS)
            if previous:
                rec = json.loads((previous/'per_image_cache'/f'{path.stem}.json').read_text())
                if rec['message'] != message or rec['source_sha256'] != reference_manifest[path.name]:
                    raise RuntimeError('Saved main input/payload mismatch.')
                with Image.open(previous/'watermarked'/f'{path.stem}.png') as im:marked=im.convert('RGB')
                embedding = dict(rec['embedding'])
                embedding['embedding_timing_source'] = 'completed main run'
            else:
                sync();t=time.perf_counter()
                with torch.inference_mode():marked=model.encode(cover,message,MODE='binary',WM_STRENGTH=1.0)
                sync();encode_seconds=time.perf_counter()-t
                embedding = {'image':path.name,**quality(cover,marked),'embedding_seconds':encode_seconds,'embedding_timing_source':'current additional run'}
            if marked.size != (512,512):raise RuntimeError('Expected 512 x 512 watermarked pixels.')
            target = model.ecc.encode_binary([message])[0]
            measurements = []
            for strength in strengths:
                t=time.perf_counter();changed=perspective(marked,strength);transform_time=time.perf_counter()-t
                sync();t=time.perf_counter();metrics,raw=decode(model,changed,target,message,device);sync();decode_time=time.perf_counter()-t
                if index == 0:
                    public = model.decode(changed,MODE='binary')
                    if bool(public[1]) != bool(raw[1]) or (raw[1] and (public[0] != raw[0] or int(public[2]) != int(raw[2]))):
                        raise RuntimeError('Raw prediction path differs from public TrustMark decode.')
                row = {'image':path.name,'fraction':strength,'corner_offset_percent':round(100*strength,6),
                       **metrics,**quality(marked,changed),'transform_seconds':transform_time,'decode_seconds':decode_time,
                       'matches_main_endpoint':None}
                if strength in [0,.1]:
                    condition = 'clean' if strength == 0 else 'perspective_only'
                    row['matches_main_endpoint'] = (row['exact_message'],row['bit_errors']) == old_endpoints[(path.name,condition)]
                measurements.append(row)
                if index < cfg['example_images']:
                    example=run/'examples'/path.stem;example.mkdir(parents=True,exist_ok=True)
                    changed.save(example/f"perspective_{str(strength).replace('.','p')}.png")
            rec={'signature':signature,'image':path.name,'embedding':embedding,'measurements':measurements}
            save_json(saved,rec);records.append(rec)
            save_json(run/'status.json',{'status':'running','completed':len(records),'planned':len(paths),'is_full_validation_run':len(paths)==5000})
        summaries[kind] = report(run,name,records,strengths,time.perf_counter()-start)
        write_csv(run/'embedding_quality.csv',[rec['embedding'] for rec in records])
        endpoint_rows = [m for rec in records for m in rec['measurements'] if m['matches_main_endpoint'] is not None]
        save_json(run/'main_endpoint_comparison.json',{'comparisons':len(endpoint_rows),'matches':sum(m['matches_main_endpoint'] for m in endpoint_rows),
                  'note':'Controls compare clean and 10% perspective with saved main results. Regenerated inputs or another device may differ numerically.'})
        save_json(run/'status.json',{'status':'complete','completed':len(records),'planned':len(paths),
                  'elapsed_this_invocation_seconds':time.perf_counter()-start,'is_full_validation_run':len(paths)==5000})
        destination=report_root/kind;destination.mkdir(parents=True,exist_ok=True)
        for p in run.iterdir():
            if p.is_file():shutil.copyfile(p,destination/p.name)
        shutil.copytree(run/'graphs',destination/'graphs',dirs_exist_ok=True)
        print(f'Saved results/{run_id}/{kind}',flush=True)
        del model
    comparison(report_root,summaries)
    save_json(report_root/'status.json',{'status':'complete','models':cfg['models'],'images_per_model':len(paths),
              'conditions_per_image':len(strengths),'is_full_validation_run':len(paths)==5000,'experiment_role':'later additional experiment'})
    return report_root


if __name__ == '__main__':
    main()
