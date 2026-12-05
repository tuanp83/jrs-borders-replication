"""Paper B, alternative outcome: monthly tropospheric NO2 columns from Sentinel-5P TROPOMI, NASA HAQAST Level-3 product
HAQ_TROPOMI_NO2_GLOBAL_M_L3 version 2.4 (0.1 x 0.1 degree, QA >= 0.75), distributed by NASA GES DISC. Granules found through CMR and downloaded
with the Earthdata token in EARTHDATA_TOKEN (or EARTHDATA_TOKEN_FILE) (sent only in the Authorization header to GES DISC / Earthdata hosts).
Files go to ../data/TROPOMI_NO2/HAQ_M_L3/. Usage: python3 b6_download_no2.py [max_files]"""
import json, os, sys, time, urllib.request
OUT = os.path.expanduser('../data/TROPOMI_NO2/HAQ_M_L3/'); os.makedirs(OUT, exist_ok=True)
TOKEN = os.environ.get('EARTHDATA_TOKEN') or open(os.path.expanduser(os.environ['EARTHDATA_TOKEN_FILE'])).read().strip()   # NASA Earthdata token; MAXF = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
q = 'https://cmr.earthdata.nasa.gov/search/granules.json?short_name=HAQ_TROPOMI_NO2_GLOBAL_M_L3&version=2.4&page_size=2000&sort_key=start_date'
urls = [l['href'] for e in json.loads(urllib.request.urlopen(q, timeout=120).read())['feed']['entry'] for l in e['links']
        if l['href'].startswith('https://data.gesdisc.earthdata.nasa.gov/') and l['href'].endswith('.nc4')]
urls = sorted(set(urls)); print('granules:', len(urls), flush=True)
class Keep(urllib.request.HTTPRedirectHandler):   # keep the token only on Earthdata hosts across redirects
    def redirect_request(self, req, fp, code, msg, hdrs, newurl):
        r = super().redirect_request(req, fp, code, msg, hdrs, newurl)
        if r is not None and ('earthdata.nasa.gov' in newurl or 'gesdisc' in newurl): r.add_unredirected_header('Authorization', 'Bearer ' + TOKEN)
        return r
op = urllib.request.build_opener(Keep, urllib.request.HTTPCookieProcessor())
n_new = 0
for u in urls[:MAXF]:
    dst = OUT + u.rsplit('/', 1)[1]
    if os.path.exists(dst) and os.path.getsize(dst) > 0: continue
    for k in range(4):
        try:
            r = urllib.request.Request(u); r.add_unredirected_header('Authorization', 'Bearer ' + TOKEN)
            with op.open(r, timeout=180) as resp, open(dst + '.part', 'wb') as fo:
                while True:
                    b = resp.read(1 << 20)
                    if not b: break
                    fo.write(b)
            import h5py
            with h5py.File(dst + '.part', 'r') as hh: list(hh.keys())   # integrity check (netCDF-4 is HDF5)
            os.replace(dst + '.part', dst); n_new += 1; print('ok', os.path.basename(dst), os.path.getsize(dst) // 1_000_000, 'MB', flush=True); break
        except Exception as e:
            print('retry', os.path.basename(dst), type(e).__name__, getattr(e, 'code', ''), str(e)[:120], flush=True); time.sleep(5 * (k + 1))
print('done:', n_new, 'new;', OUT)
