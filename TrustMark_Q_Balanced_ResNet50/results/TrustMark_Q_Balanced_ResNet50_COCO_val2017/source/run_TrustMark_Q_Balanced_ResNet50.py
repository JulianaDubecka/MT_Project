"""TrustMark Q Balanced (ResNet-50) robustness study. Open in VS Code and click Run Python File.

Settings: TrustMark_Q_Balanced_ResNet50_config.json. No training; all available selected images
are evaluation images. All paths are relative to this script, not the terminal.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import random
import shutil
import sys
import ssl
import urllib.request
import zipfile
import time
from importlib.metadata import version
from pathlib import Path

import certifi
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm
from trustmark import TrustMark

import experiment_utils as shared

ROOT = Path(__file__).resolve().parent


def quality(reference, candidate):
    """RGB PSNR and Wang-style SSIM: Gaussian 11x11/sigma 1.5, population covariance.

    PSNR uses the full RGB frame, including any perspective borders. SSIM uses
    all valid 11x11 image windows without an overlap mask. PSNR infinity is
    represented as null plus psnr_infinite=True, never as an arbitrary finite cap.
    """
    a, b = np.asarray(reference), np.asarray(candidate)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError('Quality inputs must be RGB images of equal dimensions.')
    if min(a.shape[:2]) < 11:
        raise ValueError('Image is smaller than the SSIM window.')
    count = (a.shape[0]-10)*(a.shape[1]-10)
    mse = float(np.square(a.astype(np.float64)-b.astype(np.float64)).mean())
    x=torch.from_numpy(a.astype(np.float64)).permute(2,0,1)[None]
    y=torch.from_numpy(b.astype(np.float64)).permute(2,0,1)[None]
    values=torch.cat([x,y,x*x,y*y,x*y],dim=1)
    axis=torch.arange(-5,6,dtype=torch.float64)
    g=torch.exp(-(axis*axis)/(2*1.5**2)); g/=g.sum()
    horizontal=g.reshape(1,1,1,11).expand(15,1,1,11)
    vertical=g.reshape(1,1,11,1).expand(15,1,11,1)
    moments=torch.nn.functional.conv2d(values,horizontal,groups=15)
    moments=torch.nn.functional.conv2d(moments,vertical,groups=15)
    ux,uy,ex2,ey2,exy=torch.chunk(moments,5,dim=1)
    vx=(ex2-ux*ux).clamp(min=0); vy=(ey2-uy*uy).clamp(min=0)
    covariance=exy-ux*uy
    c1,c2=(0.01*255)**2,(0.03*255)**2
    score=((2*ux*uy+c1)*(2*covariance+c2))/((ux*ux+uy*uy+c1)*(vx+vy+c2))
    ssim=float(score.mean())
    return {'psnr_db': None if mse == 0 else float(10*math.log10(255**2/mse)),
            'psnr_infinite': mse == 0, 'ssim': ssim,
            'valid_quality_fraction':count/(a.shape[0]*a.shape[1]), 'mse':mse}


def condition_list(cfg):
    result=shared.conditions({**cfg,'include_perspective':True})
    # The prefix before JPEG is essential for stage-by-stage chain comparisons.
    for scale in cfg['resize_factors']:
        result.append({'name':f'resize_perspective_{scale}', 'kind':'resize_perspective',
                       'scale':scale,'primary':False})
    return result


def modify(image, condition, cfg):
    if condition['kind']=='resize_perspective':
        size=(round(512*condition['scale']),)*2
        return shared.perspective(image.resize(size,Image.Resampling.LANCZOS),cfg['perspective_fraction'])
    return shared.transform(image,condition,cfg)


def resize_for_quality(changed, reference_size):
    """Match dimensions for PSNR/SSIM only. Never undo a perspective warp."""
    if changed.size == reference_size:
        return changed.copy()
    return changed.resize(reference_size, Image.Resampling.LANCZOS)


def table(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def wilson(successes,n):
    z=1.959963984540054; p=successes/n; d=1+z*z/n
    mid=(p+z*z/(2*n))/d; half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return max(0,mid-half),min(1,mid+half)


def summarize(run,records,conds,cfg):
    rows=[row for rec in records for row in rec['conditions']]
    embedding=[rec['embedding'] for rec in records]
    table(run/'per_image_metrics.csv',rows)
    table(run/'embedding_quality.csv',embedding)
    summary=[]
    for c in conds:
        group=[r for r in rows if r['condition']==c['name']]; n=len(group)
        successes=sum(r['exact_message'] for r in group); low,high=wilson(successes,n)
        bit=np.asarray([r['bit_accuracy'] for r in group])
        finite=[r['transformation_psnr_db'] for r in group if r['transformation_psnr_db'] is not None]
        summary.append({'condition':c['name'],'n_images':n,'successful_messages':successes,
            'failed_messages':n-successes,'exact_message_rate':successes/n,'exact_message_ci_low':low,
            'exact_message_ci_high':high,'mean_bit_accuracy':float(bit.mean()),
            'bit_accuracy_ci_low':shared.bootstrap(bit,cfg['seed'],cfg['bootstrap_repeats'])[0],
            'bit_accuracy_ci_high':shared.bootstrap(bit,cfg['seed'],cfg['bootstrap_repeats'])[1],
            'mean_ber':float(np.mean([r['ber'] for r in group])),
            'ecc_success_rate':float(np.mean([r['ecc_success'] for r in group])),
            'wrong_message_after_ecc_count':sum(r['ecc_success'] and not r['exact_message'] for r in group),
            'exact_codeword_rate':float(np.mean([r['exact_codeword'] for r in group])),
            'mean_finite_transformation_psnr_db':float(np.mean(finite)) if finite else None,
            'infinite_transformation_psnr_count':n-len(finite),
            'mean_transformation_ssim':float(np.mean([r['transformation_ssim'] for r in group])),
            'mean_valid_quality_fraction':float(np.mean([r['quality_valid_fraction'] for r in group])),
            'mean_decode_seconds':float(np.mean([r['decode_seconds'] for r in group])),
            'mean_transform_seconds':float(np.mean([r['transform_seconds'] for r in group])),
            'mean_quality_seconds':float(np.mean([r['quality_seconds'] for r in group])),
            'width':group[0]['width'],'height':group[0]['height'],
            'mean_encoded_file_bytes':float(np.mean([r['encoded_file_bytes'] for r in group]))})
    table(run/'condition_summary.csv',summary)
    clean=next(x for x in summary if x['condition']=='clean')
    comparison=[{'condition':r['condition'],
                 'recovery_difference_from_clean_pp':100*(r['exact_message_rate']-clean['exact_message_rate']),
                 'bit_accuracy_difference_from_clean_pp':100*(r['mean_bit_accuracy']-clean['mean_bit_accuracy'])} for r in summary]
    table(run/'comparison_to_clean.csv',comparison)
    graph_results(run,summary,embedding,conds,cfg)
    lines=[f"# {cfg['model_full_name']} — transformation-only evaluation",'',
        f"Dataset scope: **{cfg['scope']}**. Evaluated **{len(records):,} source images**; no adaptation or training split.",'',
        '| Condition | Successful / total | Message recovery | Raw bit accuracy | ECC success |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in summary:
        lines.append(f"| {r['condition']} | {r['successful_messages']} / {r['n_images']} | {r['exact_message_rate']:.2%} | {r['mean_bit_accuracy']:.2%} | {r['ecc_success_rate']:.2%} |")
    lines+=['','## Quality and interpretation','',
        'Embedding PSNR/SSIM compare the prepared original with its watermarked copy, once per image.',
        'Transformation PSNR/SSIM compare each actual transformed image with the watermarked reference, without reversing perspective or excluding its borders. If dimensions differ, LANCZOS resizing matches the reference dimensions for scoring only. These are pixel-similarity scores affected by geometric displacement and any resizing, not proof of perceptual quality.',
        'The decoder receives the actual transformed image before any size matching used for scoring. PSNR covers all pixels; SSIM uses valid 11x11 windows, with no geometric overlap mask.',
        'PSNR infinity is stored as null plus an explicit infinity flag/count. Finite PSNR chart means exclude infinite observations and are labelled accordingly.',
        'Complete-message recovery requires successful ECC AND an exact match with the original 61-bit useful payload. Raw bit accuracy/BER are measured over all 100 coded bits.',
        'Exact recovery intervals: Wilson 95%. Bit accuracy intervals: bootstrap of independent source images, retaining coded bits within each image. No false-positive-rate claim is made.',
        'All charts are in graphs/. Transformation-only results do not establish an adaptation benefit. Prior observed images are included in this descriptive whole-collection evaluation; this is not an untouched final adaptation test.']
    (run/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return summary


def graph_results(run,summary,embedding,conds,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=run/'graphs';out.mkdir(exist_ok=True)
    labels=[r['condition'] for r in summary]; x=np.arange(len(labels))
    def bars(filename,panels):
        fig,axes=plt.subplots(len(panels),1,figsize=(15,4*len(panels)+3),sharex=True,squeeze=False)
        for ax,(key,title) in zip(axes[:,0],panels):
            vals=[float(r[key]) if r[key] is not None else np.nan for r in summary]
            ax.bar(x,vals);ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
            if 'rate' in key or key=='mean_bit_accuracy':ax.set_ylim(0,1.05)
            if key in ['exact_message_rate','mean_bit_accuracy']:
                prefix='exact_message' if key=='exact_message_rate' else 'bit_accuracy'
                lows=[r[prefix+'_ci_low'] for r in summary];highs=[r[prefix+'_ci_high'] for r in summary]
                ax.errorbar(x,vals,yerr=[np.maximum(0,np.asarray(vals)-lows),np.maximum(0,np.asarray(highs)-vals)],fmt='none',color='black',capsize=2)
            if key in ['mean_bit_accuracy','mean_ber']:ax.axhline(0.5,color='gray',linestyle='--',linewidth=1)
        axes[-1,0].set_xticks(x,labels,rotation=65,ha='right')
        fig.tight_layout();fig.savefig(out/filename,dpi=150);plt.close(fig)
    bars('01_recovery_rates.png',[('exact_message_rate','Exact message recovery'),('ecc_success_rate','ECC success'),('exact_codeword_rate','Exact coded word')])
    bars('02_success_failure_counts.png',[('successful_messages','Successful messages'),('failed_messages','Failed messages'),('wrong_message_after_ecc_count','Wrong message after ECC')])
    bars('03_bits.png',[('mean_bit_accuracy','Raw bit accuracy'),('mean_ber','Raw BER')])
    psnr_label = 'Pixel-similarity PSNR, finite-only mean (dB)'
    ssim_label = 'Pixel-similarity SSIM (no reversal)'
    support_label = 'SSIM window support fraction'
    bars('04_transformation_quality.png',[('mean_finite_transformation_psnr_db',psnr_label),('mean_transformation_ssim',ssim_label),('mean_valid_quality_fraction',support_label)])
    bars('05_timing.png',[('mean_decode_seconds','Decode seconds / image'),('mean_transform_seconds','Transform seconds / image'),('mean_quality_seconds','Quality seconds / image')])
    bars('06_dimensions_and_files.png',[('width','Output width (pixels)'),('height','Output height (pixels)'),('mean_encoded_file_bytes','Encoded output bytes (PNG/JPEG)')])
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    axes[0].hist([r['psnr_db'] for r in embedding if r['psnr_db'] is not None],bins=40)
    axes[0].set_xlabel('Embedding PSNR (dB), finite values');axes[0].set_ylabel('Images')
    axes[1].hist([r['ssim'] for r in embedding],bins=40);axes[1].set_xlabel('Embedding SSIM')
    axes[2].hist([r['embedding_seconds'] for r in embedding],bins=40);axes[2].set_xlabel('Embedding seconds / image')
    fig.tight_layout();fig.savefig(out/'07_watermark_visibility.png',dpi=150);plt.close(fig)
    lookup={r['condition']:r for r in summary}
    fig,axes=plt.subplots(1,2,figsize=(12,5))
    for scale in cfg['resize_factors']:
        for q in cfg['jpeg_qualities']:
            names=['clean',f'resize_{scale}',f'resize_perspective_{scale}',f'chain_{scale}_{q}']
            for ax,key in zip(axes,['exact_message_rate','mean_bit_accuracy']):
                ax.plot(range(4),[lookup[n][key] for n in names],marker='o',label=f'scale {scale}, Q{q}')
    for ax,title in zip(axes,['Exact message recovery','Raw bit accuracy']):
        ax.set_xticks(range(4),['Clean','Downscale','+ Perspective','+ JPEG']);ax.set_ylim(0,1.05)
        ax.set_title(title);ax.legend(fontsize=8);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'08_chain_stage_comparison.png',dpi=150);plt.close(fig)
    baseline=lookup['clean']
    for r in summary:
        r['recovery_change_pp']=100*(r['exact_message_rate']-baseline['exact_message_rate'])
        r['bit_accuracy_change_pp']=100*(r['mean_bit_accuracy']-baseline['mean_bit_accuracy'])
    bars('09_comparison_to_clean.png',[('recovery_change_pp','Recovery change (percentage points)'),('bit_accuracy_change_pp','Bit accuracy change (percentage points)')])


def download_training(dataset):
    """Optional large official COCO training download, only for scope trainval2017."""
    images=dataset/'train2017'
    if len(list(images.glob('*.jpg')))==118287:return images
    archive=dataset/'train2017.zip'
    if not archive.exists():
        url='https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip'
        partial=archive.with_suffix('.zip.part')
        offset=partial.stat().st_size if partial.exists() else 0
        request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'} if offset else {})
        with urllib.request.urlopen(request,context=ssl.create_default_context(cafile=certifi.where()),timeout=120) as response:
            if offset and response.status!=206:offset=0
            if offset and not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                raise RuntimeError('Unexpected partial download response.')
            remaining=int(response.headers.get('Content-Length',0))
            if remaining and shutil.disk_usage(dataset).free < remaining + (remaining+offset)*1.1:
                raise RuntimeError('Insufficient disk space for the large training archive plus extracted images.')
            print('Downloading the much larger COCO training archive; validation images alone are not whole train+val.',flush=True)
            with partial.open('ab' if offset else 'wb') as f,tqdm(total=offset+remaining,initial=offset,unit='B',unit_scale=True) as bar:
                while block:=response.read(1024*1024):f.write(block);bar.update(len(block))
        partial.replace(archive)
    images.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise RuntimeError('COCO training archive CRC check failed.')
        members=[m for m in z.infolist() if m.filename.startswith('train2017/') and m.filename.endswith('.jpg')]
        if len(members)!=118287:raise RuntimeError('Unexpected training archive image count.')
        for m in tqdm(members,desc='Extract COCO training'):
            (images/Path(m.filename).name).write_bytes(z.read(m))
    shared.save_json(dataset/'train_download_record.json',{'url':'https://s3.amazonaws.com/images.cocodataset.org/zips/train2017.zip','archive_sha256':shared.sha256(archive),'images':118287})
    return images


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=ROOT/'TrustMark_Q_Balanced_ResNet50_config.json')
    args=parser.parse_args();cfg=json.loads(args.config.read_text())
    if cfg.get('model_type') != 'Q' or cfg.get('model_full_name') != 'TrustMark Q Balanced (ResNet-50)':
        raise ValueError('This file requires its matching TrustMark_Q_Balanced_ResNet50 configuration.')
    if cfg.get('quality_method') != 'pixel_similarity_no_reversal':
        raise ValueError('Use the updated configuration with quality_method=pixel_similarity_no_reversal and a new run_name; archived aligned-quality runs must remain separate.')
    if cfg['scope'] not in ['val2017','trainval2017']:
        raise ValueError('scope must be val2017 or trainval2017')
    dataset=(ROOT/cfg['dataset_directory']).resolve()
    validation=shared.download_coco(dataset)
    paths=sorted(validation.glob('*.jpg'))
    if cfg['scope']=='trainval2017':
        train=download_training(dataset)
        paths+=sorted(train.glob('*.jpg'))
    expected=5000 if cfg['scope']=='val2017' else 123287
    if len(paths)!=expected or len({p.name for p in paths})!=expected:
        raise RuntimeError('Dataset image count or identity check failed.')
    if cfg.get('image_limit') is not None:paths=paths[:int(cfg['image_limit'])]
    run=ROOT/'outputs'/cfg['run_name'];run.mkdir(parents=True,exist_ok=True)
    if (run/'config.json').exists() and json.loads((run/'config.json').read_text())!=cfg:
        raise RuntimeError('Use a new run_name after changing the configuration.')
    shared.save_json(run/'config.json',cfg)
    source=run/'source';source.mkdir(exist_ok=True)
    for p in [Path(__file__),Path(shared.__file__),args.config,ROOT/'requirements.txt']:
        shutil.copyfile(p,source/p.name)
    hashes={p.name:shared.sha256(p) for p in [Path(__file__),Path(shared.__file__)]}
    os.environ.setdefault('SSL_CERT_FILE',certifi.where())
    random.seed(cfg['seed']);torch.manual_seed(cfg['seed'])
    device='mps' if torch.backends.mps.is_available() else 'cpu'
    torch.set_num_threads(cfg['quality_cpu_threads'])
    def sync():
        if device=='mps':torch.mps.synchronize()
    shared.save_json(run/'environment.json',{'python':sys.version,'platform':platform.platform(),'device':device,
                     'packages':{p:version(p) for p in ['trustmark','torch','torchvision','numpy','Pillow','matplotlib','certifi']},'code_hashes':hashes})
    cfg_signature=hashlib.sha256(json.dumps({'config':cfg,'code':hashes},sort_keys=True).encode()).hexdigest()
    cache=run/'per_image_cache';cache.mkdir(exist_ok=True)
    marked_dir=run/'watermarked';marked_dir.mkdir(exist_ok=True)
    examples=run/'examples';examples.mkdir(exist_ok=True)
    conds=condition_list(cfg);shared.save_json(run/'conditions.json',conds)
    start=time.perf_counter();print(f"{cfg['model_full_name']}: {len(paths):,} images, {len(conds)} conditions, device {device}. NO TRAINING.",flush=True)
    model=TrustMark(model_type=cfg['model_type'],device=device,use_ECC=True,encoding_type=TrustMark.Encoding.BCH_5,loadRemover=False)
    if model.encoder is None or model.decoder is None:raise RuntimeError('Model loading failed.')
    import trustmark
    md=Path(trustmark.__file__).parent/'models'
    checkpoint_hashes={n:shared.sha256(md/n) for n in [f"trustmark_{cfg['model_type']}.yaml",f"encoder_{cfg['model_type']}.ckpt",f"decoder_{cfg['model_type']}.ckpt"]}
    shared.save_json(run/'checkpoint_hashes.json',checkpoint_hashes)
    cfg_signature=hashlib.sha256(json.dumps({'config':cfg,'code':hashes,'packages':json.loads((run/'environment.json').read_text())['packages'],'checkpoints':checkpoint_hashes},sort_keys=True).encode()).hexdigest()
    records=[];manifest=[]
    for index,path in enumerate(tqdm(paths,desc='Watermark / transformations / metrics')):
        source_hash=shared.sha256(path)
        manifest.append({'image':path.name,'collection':path.parent.name,'source_sha256':source_hash})
        result_file=cache/f'{path.stem}.json'
        if result_file.exists():
            record=json.loads(result_file.read_text())
            if record['signature']!=cfg_signature or record['source_sha256']!=source_hash:
                raise RuntimeError('Cache provenance mismatch; use a new run_name.')
            if cfg['save_watermarked'] and not (marked_dir/f'{path.stem}.png').exists():
                raise RuntimeError('Cached watermarked file missing; restore it or use a new run_name.')
            records.append(record);continue
        with Image.open(path) as image:
            original_size=list(image.size)
            cover=ImageOps.fit(ImageOps.exif_transpose(image).convert('RGB'),(512,512),Image.Resampling.LANCZOS)
        rng=random.Random(f"{cfg['seed']}:{path.name}:payload")
        message=''.join(str(rng.randrange(2)) for _ in range(model.schemaCapacity()))
        sync();t=time.perf_counter()
        with torch.no_grad():marked=model.encode(cover,message,MODE='binary',WM_STRENGTH=1.0)
        sync();encode_seconds=time.perf_counter()-t
        if cfg['save_watermarked']:marked.save(marked_dir/f'{path.stem}.png')
        eq=quality(cover,marked);eq.update(image=path.name,embedding_seconds=encode_seconds)
        target=model.ecc.encode_binary([message])[0]
        rows=[]
        for c in conds:
            t=time.perf_counter();changed=modify(marked,c,cfg);transform_seconds=time.perf_counter()-t
            # Score the actual transformed pixels: size matching only, no inverse warp.
            t=time.perf_counter();score_image=resize_for_quality(changed,marked.size)
            tq=quality(marked,score_image);quality_seconds=time.perf_counter()-t
            sync();t=time.perf_counter()
            prepared=model.get_the_image_for_processing(changed).resize((model.model_resolution_dec,)*2,Image.Resampling.BILINEAR)
            tensor=to_tensor(prepared).unsqueeze(0).to(device)*2-1
            with torch.no_grad():bits=(model.decoder.decoder(tensor)>0).cpu().numpy()
            payload,ok,schema=model.ecc.decode_bitstream(bits,MODE='binary')[0]
            sync();decode_seconds=time.perf_counter()-t
            if index==0:
                public=model.decode(changed,MODE='binary')
                assert bool(public[1])==bool(ok)
                if ok:assert public[0]==payload and int(public[2])==int(schema)
            bit_errors=int(np.count_nonzero(bits[0]!=target));exact=bool(ok) and payload==message
            buf=io.BytesIO()
            if c['kind'] in ['jpeg','resize_jpeg','chain']:
                # Recreate the final JPEG bytes from its pre-JPEG stage, not a second encode.
                pre=marked if c['kind']=='jpeg' else (marked.resize((round(512*c['scale']),)*2,Image.Resampling.LANCZOS))
                if c['kind']=='chain':pre=shared.perspective(pre,cfg['perspective_fraction'])
                pre.save(buf,format='JPEG',quality=c['quality'],subsampling=2,optimize=False,progressive=False)
                suffix='.jpg'
            else:changed.save(buf,format='PNG');suffix='.png'
            if index<cfg['example_images'] or cfg['save_all_transformed']:
                d=examples/path.stem;d.mkdir(exist_ok=True)
                (d/(c['name']+suffix)).write_bytes(buf.getvalue())
            rows.append({'image':path.name,'condition':c['name'],'exact_message':int(exact),'ecc_success':int(bool(ok)),
                'bit_errors':bit_errors,'ber':bit_errors/100,'bit_accuracy':1-bit_errors/100,'exact_codeword':int(bit_errors==0),
                'transformation_psnr_db':tq['psnr_db'],'transformation_psnr_infinite':tq['psnr_infinite'],
                'transformation_ssim':tq['ssim'],'quality_valid_fraction':tq['valid_quality_fraction'],
                'width':changed.width,'height':changed.height,'storage_encoding':'JPEG' if suffix=='.jpg' else 'PNG','encoded_file_bytes':len(buf.getvalue()),
                'transform_seconds':transform_seconds,'decode_seconds':decode_seconds,'quality_seconds':quality_seconds})
        record={'signature':cfg_signature,'source_sha256':source_hash,'image':path.name,'source_size':original_size,
                'message':message,'embedding':eq,'conditions':rows}
        shared.save_json(result_file,record);records.append(record)
        shared.save_json(run/'status.json',{'status':'running','completed':len(records),'planned':len(paths)})
    shared.save_json(run/'manifest.json',manifest)
    summary=summarize(run,records,conds,cfg)
    finite=[r['embedding']['psnr_db'] for r in records if r['embedding']['psnr_db'] is not None]
    shared.save_json(run/'embedding_summary.json',{'n_images':len(records),'mean_finite_psnr_db':float(np.mean(finite)) if finite else None,'infinite_psnr_count':len(records)-len(finite),'mean_ssim':float(np.mean([r['embedding']['ssim'] for r in records])),'mean_embedding_seconds':float(np.mean([r['embedding']['embedding_seconds'] for r in records])),'ssim':{'window':11,'sigma':1.5,'population_covariance':True,'channel_aggregation':'mean RGB','data_range':255,'valid_window_support_only':True}})
    shared.save_json(run/'status.json',{'status':'complete','completed':len(records),'planned':len(paths),
        'elapsed_this_invocation_seconds':time.perf_counter()-start,
        'scope':cfg['scope'],'limited_test':cfg.get('image_limit') is not None})
    report=ROOT/'results'/cfg['run_name'];report.mkdir(parents=True,exist_ok=True)
    for p in run.iterdir():
        if p.is_file():shutil.copyfile(p,report/p.name)
    shutil.copytree(run/'graphs',report/'graphs',dirs_exist_ok=True)
    shutil.copytree(source,report/'source',dirs_exist_ok=True)
    print(f'COMPLETE: {len(records):,} images. Report and graphs: {report}',flush=True)


if __name__=='__main__':main()
