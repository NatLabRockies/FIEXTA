import argparse
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import requests
from PIL import Image
from scipy import ndimage
from shapely.geometry import Point, box

cd = os.path.dirname(os.path.abspath(__file__))
MERC = 20037508.342789244
ZOOM = 16
WORKERS = 16
RESOURCES = 'https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson'

# ASPRS LAS 1.4 classes excluded from the surface: low noise, wire guard, wire conductor, high noise [ASPRS, 2019]
EXCLUDED_CLASSES = [7, 13, 14, 18]


def ask(label, cast=str, default=None):
    while True:
        s = input(label + ('' if default is None else f' [{default}]') + ': ').strip()
        if not s and default is not None:
            return default
        try:
            if s:
                return cast(s)
        except ValueError:
            pass
        print('  invalid value')


parser = argparse.ArgumentParser()
parser.add_argument('--lat', type=float, help='center latitude')
parser.add_argument('--lon', type=float, help='center longitude')
parser.add_argument('--half-width', type=float, help='[m] half side of the square area')
parser.add_argument('--ept', help='EPT URL of the USGS 3DEP survey (default: choose from those covering the area)')
parser.add_argument('--name', help='project name, output is data/dsm_<name>.png/.json')
args = parser.parse_args()

if args.lat is None:
    args.lat = ask('Latitude', float)
if args.lon is None:
    args.lon = ask('Longitude', float)
if args.half_width is None:
    args.half_width = ask('Half width [m]', float, 2000.0)

#%% USGS 3DEP surveys covering the area, ranked by full coverage, recency and point density
if args.ept is None:
    dlat = np.degrees(args.half_width / 6378137)
    dlon = dlat / np.cos(np.radians(args.lat))
    square = box(args.lon - dlon, args.lat - dlat, args.lon + dlon, args.lat + dlat)

    surveys = gpd.read_file(RESOURCES)
    hits = surveys[surveys.intersects(Point(args.lon, args.lat))].copy()
    if hits.empty:
        raise SystemExit(f'No USGS 3DEP point cloud covers {args.lat:.4f}, {args.lon:.4f}')

    hits['full_cover'] = hits.covers(square)
    hits['pts_per_m2'] = hits['count'] / hits.to_crs('EPSG:6933').area
    hits['year'] = hits['name'].str.extract(r'(\d{4})').astype(float)
    hits['ept'] = hits['url'].str.replace('ept.json', '', regex=False)
    hits = hits.sort_values(['full_cover', 'year', 'pts_per_m2'], ascending=False).reset_index(drop=True)

    pd.set_option('display.width', 250)
    print(f'\nSurveys covering {args.lat:.4f}, {args.lon:.4f} (square half-width {args.half_width:g} m):\n')
    print(hits[['name', 'year', 'full_cover', 'pts_per_m2']].to_string(float_format='%.1f'), '\n')
    while (i := ask('Select survey', int, 0)) not in hits.index:
        print('  invalid value')
    args.ept = hits.loc[i, 'ept']

if args.name is None:
    args.name = ask('Project name')
out = os.path.join(cd, 'data', f'dsm_{args.name}')
if os.path.exists(out + '.png') and ask(f'{out}.png exists, overwrite? (y/n)', default='n').lower() != 'y':
    raise SystemExit('Aborted')

#%% Output grid aligned with Web Mercator pixels at the given zoom
res = 2 * MERC / (256 * 2 ** ZOOM)
xc = np.radians(args.lon) * 6378137
yc = np.log(np.tan(np.pi / 4 + np.radians(args.lat) / 2)) * 6378137
hw = args.half_width / np.cos(np.radians(args.lat))

px0 = int(np.floor((xc - hw + MERC) / res))
py0 = int(np.floor((MERC - (yc + hw)) / res))
nx = ny = int(np.ceil(2 * hw / res))
xmin, ymax = px0 * res - MERC, MERC - py0 * res
xmax, ymin = xmin + nx * res, ymax - ny * res

#%% EPT octree traversal down to the depth where point spacing is below half a pixel
session = requests.Session()
ept = session.get(args.ept + 'ept.json', timeout=60).json()
b = ept['bounds']
cube = b[3] - b[0]
depth_max = int(np.ceil(np.log2(cube / ept['span'] / (res / 2))))


def node_bounds(key):
    d, x, y, _ = map(int, key.split('-'))
    size = cube / 2 ** d
    return b[0] + x * size, b[1] + y * size, b[0] + (x + 1) * size, b[1] + (y + 1) * size


def overlaps(key):
    x0, y0, x1, y1 = node_bounds(key)
    return x0 < xmax and x1 > xmin and y0 < ymax and y1 > ymin


def collect(hier_key, nodes):
    hier = session.get(f"{args.ept}ept-hierarchy/{hier_key}.json", timeout=60).json()
    for key, count in hier.items():
        if int(key.split('-')[0]) > depth_max or not overlaps(key):
            continue
        if count == -1:
            collect(key, nodes)
        elif count > 0:
            nodes.append(key)


nodes = []
collect('0-0-0-0', nodes)
print(f'{len(nodes)} octree nodes up to depth {depth_max} ({cube / ept["span"] / 2 ** depth_max:.2f} m spacing) '
      f'for a {nx}x{ny} grid at {res * np.cos(np.radians(args.lat)):.2f} m')

#%% Highest non-noise return per pixel [Khosravipour et al., 2014]
dsm = np.full(ny * nx, -np.inf)


def fetch(key):
    r = session.get(f"{args.ept}ept-data/{key}.laz", timeout=120)
    r.raise_for_status()
    las = laspy.read(io.BytesIO(r.content))
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    keep = (x >= xmin) & (x < xmax) & (y > ymin) & (y <= ymax) & ~np.isin(np.asarray(las.classification), EXCLUDED_CLASSES)
    i = ((x[keep] - xmin) / res).astype(int)
    j = ((ymax - y[keep]) / res).astype(int)
    return j * nx + i, z[keep]


n_pts = 0
with ThreadPoolExecutor(WORKERS) as pool:
    for n, (idx, z) in enumerate(pool.map(fetch, nodes)):
        np.maximum.at(dsm, idx, z)
        n_pts += len(z)
        if n % 100 == 0:
            print(f'{n}/{len(nodes)} nodes, {n_pts:,} points')

dsm = dsm.reshape(ny, nx)
dsm[~np.isfinite(dsm)] = np.nan

# isolated spikes (birds, residual noise): drop pixels > 5 m above the 3x3 median
med = ndimage.median_filter(np.nan_to_num(dsm, nan=-1e4), size=3)
dsm[dsm - med > 5] = np.nan
print(f'{n_pts:,} points, {np.isnan(dsm).mean() * 100:.1f}% empty pixels (bare-earth fallback in the planner)')

#%% Output: Terrarium-encoded RGBA PNG (alpha = 0 where empty) and metadata
v = np.nan_to_num(np.round(dsm, 1), nan=0) + 32768
rgba = np.zeros((ny, nx, 4), np.uint8)
rgba[..., 0] = (v // 256).astype(np.uint8)
rgba[..., 1] = (v % 256).astype(np.uint8)
rgba[..., 2] = ((v % 1) * 256).astype(np.uint8)
rgba[..., 3] = np.where(np.isnan(dsm), 0, 255)
Image.fromarray(rgba, 'RGBA').save(out + '.png', optimize=True)

meta = {'zoom': ZOOM, 'px0': px0, 'py0': py0, 'width': nx, 'height': ny,
        'source': args.ept, 'product': 'Highest non-noise lidar return per pixel (USGS 3DEP point cloud)',
        'excluded_classes': EXCLUDED_CLASSES, 'center': [args.lat, args.lon], 'half_width_m': args.half_width}
with open(out + '.json', 'w') as f:
    json.dump(meta, f, indent=1)
print(f'Saved {out}.png ({os.path.getsize(out + ".png") / 1e6:.1f} MB) and {out}.json')
