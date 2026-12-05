"""Download NASA Black Marble monthly night lights (VNP46A3, version 002) for the three 10x10-degree tiles covering Vietnam
(h28v06, h28v07, h28v08; 100-110E). Granules are found through NASA CMR (cmr.earthdata.nasa.gov) and downloaded from the LAADS
Earthdata Cloud host (data.laadsdaac.earthdatacloud.nasa.gov) with the Earthdata token in EARTHDATA_TOKEN (or the file named by EARTHDATA_TOKEN_FILE), sent only
in the Authorization header to that host. 
Files go to ../data/VIIRS_BlackMarble/VNP46A3/. Usage: python3 b2_download_blackmarble.py [start YYYY-MM-DD] [end YYYY-MM-DD]"""
import json, os, sys, time, urllib.request, urllib.parse
OUT = os.path.expanduser('../data/VIIRS_BlackMarble/VNP46A3/'); os.makedirs(OUT, exist_ok=True)
TOKEN = os.environ.get('EARTHDATA_TOKEN') or open(os.path.expanduser(os.environ['EARTHDATA_TOKEN_FILE'])).read().strip()   # NASA Earthdata token
TILES = ('h28v06', 'h28v07', 'h28v08'); start = sys.argv[1] if len(sys.argv) > 1 else '2023-01-01'; end = sys.argv[2] if len(sys.argv) > 2 else '2026-12-31'
urls, page = [], 1
while True:
    q = 'https://cmr.earthdata.nasa.gov/search/granules.json?' + urllib.parse.urlencode(dict(collection_concept_id='C3860061042-LAADS', bounding_box='102,8.5,110,23.5',
        temporal=f'{start}T00:00:00Z,{end}T23:59:59Z', page_size=200, page_num=page))
    es = json.loads(urllib.request.urlopen(q, timeout=120).read())['feed']['entry']
    if not es: break
    for e in es:
        for l in e.get('links', []):
            h = l['href']
            if h.endswith('.h5') and 'earthdatacloud' in h and any(t in h for t in TILES): urls.append(h)
    page += 1
urls = sorted(set(urls)); print('granules to fetch:', len(urls), flush=True)
n_new = n_have = 0
for u in urls:
    f = u.rsplit('/', 1)[1]; dst = OUT + f
    if os.path.exists(dst) and os.path.getsize(dst) > 0: n_have += 1; continue
    for k in range(4):
        try:
            r = urllib.request.Request(u, headers={'Authorization': 'Bearer ' + TOKEN})
            with urllib.request.urlopen(r, timeout=120) as resp, open(dst + '.part', 'wb') as fo:
                while True:
                    b = resp.read(1 << 20)
                    if not b: break
                    fo.write(b)
            import h5py
            with h5py.File(dst + '.part', 'r') as hh: hh['HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields/AllAngle_Composite_Snow_Free'][0, 0]   # integrity check: truncated files fail here
            os.replace(dst + '.part', dst); n_new += 1; print('ok', f, os.path.getsize(dst) // 1_000_000, 'MB', flush=True); break
        except Exception as e:
            print('retry', f, type(e).__name__, getattr(e, 'code', ''), flush=True); time.sleep(10 * (k + 1))
print(f'done: {n_new} new, {n_have} already present, {OUT}')
