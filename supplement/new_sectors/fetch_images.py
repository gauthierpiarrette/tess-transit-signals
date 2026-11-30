"""Re-extract the supplied aperture curves from public TESScut images (network).

Example: python fetch_images.py --out reextracted
Downloaded image ZIPs are cached under the output directory. The manifest records
the actual retrieved bytes. Regenerated cutout headers may differ; compare the
extracted photometry numerically rather than assuming identical ZIP hashes.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import requests
from astropy.io import fits
from astropy.wcs import WCS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--reference', type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    reference = json.loads((args.reference / 'manifest.json').read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / 'cutouts'; cache.mkdir(exist_ok=True)
    data_dir = args.out / 'data'; data_dir.mkdir(exist_ok=True)
    products = []
    for product in reference['products']:
        sector = product['sector']
        archive = cache / f'sector{sector}.zip'
        if not archive.exists():
            response = requests.get(product['request_url'], timeout=(15, 240))
            response.raise_for_status()
            if not response.content.startswith(b'PK'):
                raise ValueError(f'Sector {sector}: response is not a ZIP')
            archive.write_bytes(response.content)
        with zipfile.ZipFile(archive) as z:
            names = [name for name in z.namelist() if name.endswith('.fits')]
            if len(names) != 1:
                raise ValueError(f'Sector {sector}: expected exactly one FITS cutout')
            payload = z.read(names[0])
        with fits.open(io.BytesIO(payload)) as hdus:
            d = hdus[1].data
            rows = np.flatnonzero((d['QUALITY'] == 0) & np.isfinite(d['TIME']))
            flux = np.array(d['FLUX'][rows], dtype=float)
            good = np.isfinite(flux).all(axis=(1, 2)) & (flux.sum(axis=(1, 2)) != 0)
            rows, flux = rows[good], flux[good]
            t = np.array(d['TIME'][rows], dtype=float)
            tx, ty = WCS(hdus[2].header).all_world2pix([[reference['ra_deg'], reference['dec_deg']]], 0)[0]
            yy, xx = np.indices(flux.shape[1:])
            radius = np.hypot(xx-tx, yy-ty)
            sky = np.median(flux[:, radius > 3.5], axis=1)
            columns = [rows, t, sky]
            for aperture in (1.5, 1.8, 2.2):
                columns.append((flux[:, radius <= aperture] - sky[:, None]).sum(axis=1))
            target = args.out / product['extracted_file']
            np.savetxt(target, np.column_stack(columns), delimiter=',', comments='',
                       header='fits_row,btjd,sky_median,flux_r1p5,flux_r1p8,flux_r2p2',
                       fmt=['%d', '%.15g', '%.15g', '%.15g', '%.15g', '%.15g'])
            index = args.out / product['ffi_index_file']
            index.write_text('fits_row,ffi_file\n' + ''.join(f'{i},{name}\n' for i, name in enumerate(d['FFI_FILE'])))
        actual = np.loadtxt(target, delimiter=',', skiprows=1)
        expected = np.loadtxt(args.reference / product['extracted_file'], delimiter=',', skiprows=1)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-9)
        if index.read_bytes() != (args.reference / product['ffi_index_file']).read_bytes():
            raise ValueError(f'Sector {sector}: input FFI list changed')
        products.append(dict(sector=sector, fits_sha256=hashlib.sha256(payload).hexdigest(),
                             zip_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                             extracted_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                             extracted_numerical_match=True))
        print(f'Sector {sector}: {len(t)} selected frames; extraction matches', flush=True)
    (args.out / 'extraction_check.json').write_text(json.dumps(dict(
        checked_utc=datetime.now(timezone.utc).isoformat(), products=products), indent=2)+'\n')


if __name__ == '__main__':
    main()
