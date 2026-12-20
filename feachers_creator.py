# Collect 15 geospatial features
import argparse
from pathlib import Path
import ee
import pandas as pd

SOIL = {'pH': ('phh2o',10), 'sand': ('sand',10), 'clay': ('clay',10),
        'silt': ('silt',10), 'SOC': ('soc',10), 'nitrogen': ('nitrogen',100),
        'bulk_density': ('bdod',100)}
SPECTRAL = ['NDVI','SAVI','BSI']
CLIMATE = ['precipitation','temperature','potential_evapotranspiration']


def indices(image):
    scl = image.select('SCL')
    # Keep vegetation, bare ground and water; exclude clouds, shadows, snow.
    mask = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6))
    r = image.select('B4').multiply(0.0001)
    n = image.select('B8').multiply(0.0001)
    b = image.select('B2').multiply(0.0001)
    s = image.select('B11').multiply(0.0001)
    nd = n.subtract(r).divide(n.add(r)).updateMask(n.add(r).neq(0))
    sa = n.subtract(r).multiply(1.5).divide(n.add(r).add(0.5)).updateMask(n.add(r).add(0.5).neq(0))
    den = s.add(r).add(n).add(b)
    bs = s.add(r).subtract(n.add(b)).divide(den).updateMask(den.neq(0))
    return nd.rename('NDVI').addBands(sa.rename('SAVI')).addBands(bs.rename('BSI')).updateMask(mask)


def extract(image, points, names, scale, crs=None):
    kwargs = dict(collection=points, reducer=ee.Reducer.first(), scale=scale, tileScale=4)
    if crs is not None:
        kwargs['crs'] = crs
    result = image.reduceRegions(**kwargs).getInfo()['features']
    rows = [f['properties'] for f in result]
    # A single-band reducer can return the property 'first'.
    if len(names) == 1:
        for row in rows:
            if names[0] not in row and 'first' in row:
                row[names[0]] = row['first']
    return pd.DataFrame(rows).reindex(columns=['row_id', *names])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', default='...')
    parser.add_argument('--input', type=Path, default=Path(__file__).with_name('TableS1_WGS84.csv'))
    parser.add_argument('--output', type=Path, default=Path('dataset.csv'))
    parser.add_argument('--authenticate', action='store_true')
    args = parser.parse_args()
    if args.authenticate:
        ee.Authenticate()
    ee.Initialize(project=args.project)
    df = pd.read_csv(args.input, encoding='utf-8-sig')
    if not {'X','Y','Type'}.issubset(df.columns):
        raise ValueError('Expected X (longitude), Y (latitude), Type')
    if not (df.X.between(-180,180) & df.Y.between(-90,90)).all():
        raise ValueError('Invalid coordinates; no rows were removed')
    names = list(SOIL) + SPECTRAL + ['elevation','slope'] + CLIMATE
    if set(names + ['row_id','target']) & set(df.columns):
        raise ValueError('Input already contains output columns')
    df['row_id'] = range(len(df))
    points = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.X),float(r.Y)]), {'row_id': int(r.row_id)}) for r in df.itertuples(index=False)])
    def merge(values):
        nonlocal df
        df = df.merge(values, on='row_id', how='left', validate='one_to_one', sort=False)
    print('SoilGrids ...', flush=True)
    for name,(asset,divisor) in SOIL.items():
        img = ee.Image(f'projects/soilgrids-isric/{asset}_mean').select(f'{asset}_0-5cm_mean').divide(divisor).rename(name)
        merge(extract(img, points, [name], 250, img.projection()))
    print('Sentinel-2 ...', flush=True)
    # Process local batches to avoid a worldwide composite request.
    spectral_rows = []
    for _, group in df.groupby([df.X.floordiv(1), df.Y.floordiv(1)], sort=False):
        for start in range(0,len(group),30):
            ids = group.row_id.iloc[start:start+30].tolist()
            local = points.filter(ee.Filter.inList('row_id', ids))
            collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED').filterBounds(local.geometry()).filterDate('2020-01-01','2025-01-01')
            if collection.size().getInfo() == 0:
                spectral_rows.append(pd.DataFrame({'row_id':ids}).reindex(columns=['row_id',*SPECTRAL]))
            else:
                spectral_rows.append(extract(collection.map(indices).median(), local, SPECTRAL, 20, 'EPSG:4326'))
            print(f'  processed {sum(len(x) for x in spectral_rows)}/{len(df)}', flush=True)
    merge(pd.concat(spectral_rows, ignore_index=True))
    print('Copernicus DEM ...', flush=True)
    dem = ee.ImageCollection('COPERNICUS/DEM/GLO30_2024_1').select('DEM')
    # Explicit grid before slope calculation; avoids default 1-degree mosaic.
    elevation = dem.mosaic().setDefaultProjection('EPSG:4326', None, 30).rename('elevation')
    slope = ee.Terrain.slope(elevation).rename('slope')
    merge(extract(elevation.addBands(slope), points, ['elevation','slope'], 30, 'EPSG:4326'))
    print('TerraClimate ...', flush=True)
    tc = ee.ImageCollection('IDAHO_EPSCOR/TERRACLIMATE').filterDate('1991-01-01','2021-01-01')
    def monthly(img):
        return img.select('pr').rename('precipitation').addBands(img.select('tmmn').add(img.select('tmmx')).multiply(0.05).rename('temperature')).addBands(img.select('pet').multiply(0.1).rename('potential_evapotranspiration'))
    def annual(year):
        year = ee.Number(year)
        start = ee.Date.fromYMD(year,1,1)
        months = tc.filterDate(start,start.advance(1,'year')).map(monthly)
        sums = months.select(['precipitation','potential_evapotranspiration']).sum()
        means = months.select('temperature').mean()
        return sums.addBands(means).updateMask(months.count().reduce(ee.Reducer.min()).eq(12))
    climate = ee.ImageCollection.fromImages(ee.List.sequence(1991,2020).map(annual)).mean()
    proj = ee.Image(tc.first()).select('pr').projection()
    merge(extract(climate, points, CLIMATE, 4638.3, proj))
    df['target'] = df.Type.eq('Fairy circle').astype(int)
    df = df.sort_values('row_id').drop(columns='row_id')
    df.to_csv(args.output, index=False, encoding='utf-8-sig', na_rep='')
    print(f'Saved {len(df)} rows to {args.output}')
    print('Missing values (unchanged):\n', df[names].isna().sum().to_string())

if __name__ == "__main__":
    main()