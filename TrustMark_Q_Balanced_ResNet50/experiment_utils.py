"""Dataset, transformation and reporting utilities for the final fixed-model study."""
import hashlib
import io
import json
import ssl
import urllib.request
import zipfile
from pathlib import Path
import certifi
import numpy as np
from PIL import Image
from tqdm import tqdm

def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def download_coco(folder):
    images = folder / 'val2017'
    if len(list(images.glob('*.jpg'))) == 5000:
        return images
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / 'val2017.zip'
    url = 'https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip'
    if not archive.exists():
        print('Downloading official COCO 2017 validation archive (~0.8 GB).', flush=True)
        partial = archive.with_suffix('.zip.part')
        # Verified TLS; a partial transfer is never treated as a complete archive.
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=context, timeout=120) as response:
            size = int(response.headers.get('Content-Length', 0))
            with partial.open('wb') as f, tqdm(total=size or None, unit='B', unit_scale=True) as bar:
                while block := response.read(1024 * 1024):
                    f.write(block)
                    bar.update(len(block))
        partial.replace(archive)
    print('Validating archive and extracting images.', flush=True)
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise RuntimeError(f'Corrupt COCO archive member: {bad}')
        members = [m for m in z.infolist() if m.filename.startswith('val2017/') and m.filename.endswith('.jpg')]
        if len(members) != 5000:
            raise RuntimeError('Expected exactly 5,000 COCO validation images.')
        for member in tqdm(members, desc='Extract COCO'):
            # Flatten known JPEG basenames; do not trust arbitrary zip paths.
            dest = images / Path(member.filename).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(member))
    save_json(folder / 'download_record.json', {'url': url, 'archive_sha256': sha256(archive),
                                               'images': 5000, 'dataset': 'COCO 2017 val'})
    return images

def conditions(config):
    output = [{'name': 'clean', 'kind': 'clean', 'primary': False}]
    for scale in config['resize_factors']:
        output.append({'name': f'resize_{scale}', 'kind': 'resize', 'scale': scale, 'primary': False})
    for quality in config['jpeg_qualities']:
        output.append({'name': f'jpeg_{quality}', 'kind': 'jpeg', 'quality': quality, 'primary': False})
    for scale in config['resize_factors']:
        for quality in config['jpeg_qualities']:
            for order in ['resize_jpeg', 'jpeg_resize']:
                output.append({'name': f'{order}_{scale}_{quality}', 'kind': order,
                               'scale': scale, 'quality': quality, 'primary': True})
    if config['include_perspective']:
        output.append({'name': 'perspective_only', 'kind': 'perspective', 'primary': False})
        for scale in config['resize_factors']:
            for quality in config['jpeg_qualities']:
                output.append({'name': f'chain_{scale}_{quality}', 'kind': 'chain',
                               'scale': scale, 'quality': quality, 'primary': False})
    return output

def jpeg(image, quality):
    buffer = io.BytesIO()
    image.save(buffer, format='JPEG', quality=quality, subsampling=2, optimize=False, progressive=False)
    buffer.seek(0)
    with Image.open(buffer) as saved:
        return saved.convert('RGB')

def perspective(image, amount):
    w, h = image.size
    src = [(0, 0), (w-1, 0), (w-1, h-1), (0, h-1)]
    dst = [(amount*(w-1), amount*(h-1)), ((1-amount)*(w-1), 0),
           (w-1, h-1), (0, (1-amount)*(h-1))]
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        rows.extend([[x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]])
        rhs.extend([u,v])
    coeff = np.linalg.solve(np.asarray(rows), np.asarray(rhs))
    return image.transform(image.size, Image.Transform.PERSPECTIVE, coeff,
                           Image.Resampling.BICUBIC, fillcolor=(0,0,0))

def transform(image, condition, config):
    def resize(x):
        return x.resize((round(512*condition['scale']),)*2, Image.Resampling.LANCZOS)
    kind = condition['kind']
    if kind == 'clean': return image.copy()
    if kind == 'resize': return resize(image)
    if kind == 'jpeg': return jpeg(image, condition['quality'])
    if kind == 'resize_jpeg': return jpeg(resize(image), condition['quality'])
    if kind == 'jpeg_resize': return resize(jpeg(image, condition['quality']))
    if kind == 'perspective': return perspective(image, config['perspective_fraction'])
    if kind == 'chain': return jpeg(perspective(resize(image), config['perspective_fraction']), condition['quality'])
    raise ValueError(kind)

def bootstrap(values, seed, repeats):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [float(values[rng.integers(len(values), size=len(values))].mean()) for _ in range(repeats)]
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]
