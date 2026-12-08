"""Point horizons are observations, never silently snapped to GRD nodes."""
from __future__ import annotations
import csv, hashlib, io, json, re, struct, zipfile
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass
class PointHorizon:
    name: str
    xy: np.ndarray
    z: np.ndarray
    profile_ids: np.ndarray | None
    crs: str
    source: str
    rejected_records: int = 0

def _dbf(data):
    if len(data)<33: raise ValueError('Повреждён DBF')
    count=struct.unpack_from('<I',data,4)[0];head,length=struct.unpack_from('<HH',data,8)
    if head<33 or length<1 or head+count*length>len(data): raise ValueError('Повреждена длина DBF')
    fields=[];offset=1
    for pos in range(32,head-1,32):
        if data[pos]==13: break
        desc=data[pos:pos+32];n=desc[:11].split(b'\0')[0].decode('ascii').upper();size=desc[16]
        fields.append((n,offset,size));offset+=size
    if offset>length: raise ValueError('Поля DBF выходят за длину записи')
    rows=[]
    for i in range(count):
        r=data[head+i*length:head+(i+1)*length]
        rows.append(None if r[:1]==b'*' else {n:r[o:o+s].decode('utf-8',errors='replace').strip() for n,o,s in fields})
    return rows

def _shp_points(data):
    if len(data)<100 or struct.unpack_from('>i',data,0)[0]!=9994: raise ValueError('Повреждён SHP')
    if struct.unpack_from('<i',data,32)[0] not in (1,11,21): raise ValueError('Поддерживаются только Point, PointZ и PointM, не линии или полигоны')
    end=struct.unpack_from('>i',data,24)[0]*2
    if end!=len(data): raise ValueError('Длина SHP не совпадает с заголовком')
    points=[];pos=100
    while pos<end:
        if pos+12>end: raise ValueError('Оборвана запись SHP')
        size=struct.unpack_from('>i',data,pos+4)[0]*2
        if size<4 or pos+8+size>end: raise ValueError('Оборвана геометрия SHP')
        kind=struct.unpack_from('<i',data,pos+8)[0]
        if kind==0:points.append((np.nan,np.nan))
        elif kind in (1,11,21) and size>=20:points.append(struct.unpack_from('<2d',data,pos+12))
        else:raise ValueError('Неподдерживаемая точечная геометрия')
        pos+=8+size
    return np.asarray(points,dtype=float)

def _numeric(value):
    try:return float(value)
    except (ValueError,TypeError):return np.nan

def load_horizons(path, value_field='VALUE', assume_metric=False, nodata=None):
    """ZIP/folder of point SHP or CSV (X,Y,VALUE[,PROFILE_ID]). No reprojection."""
    path=Path(path);value_field=value_field.upper()
    if path.is_file() and path.suffix.lower()=='.zip':
        with zipfile.ZipFile(path) as archive:
            if sum(n.file_size for n in archive.infolist())>2_000_000_000: raise ValueError('Архив превышает 2 GB распакованных данных')
            files={n.replace('\\','/'):archive.read(n) for n in archive.namelist() if not n.endswith('/')}
    elif path.is_dir():files={p.relative_to(path).as_posix():p.read_bytes() for p in path.rglob('*') if p.is_file() and p.suffix.lower() in ('.shp','.dbf','.prj','.pj4','.csv')}
    elif path.suffix.lower()=='.csv':files={path.name:path.read_bytes()}
    else:raise ValueError('Нужен ZIP, папка SHP/CSV или CSV')
    lookup={n.lower():n for n in files};out=[]
    for name in sorted(files):
        if name.lower().endswith('.shp'):
            stem=name[:-4];db=lookup.get((stem+'.dbf').lower())
            if not db:raise ValueError('Нет DBF для '+name)
            xy=_shp_points(files[name]);rows=_dbf(files[db])
            if len(rows)!=len(xy):raise ValueError('Число точек SHP и записей DBF различается')
            if not any(r is not None and value_field in r for r in rows):raise ValueError('Нет поля '+value_field+' в '+name)
            zz=np.array([_numeric(r.get(value_field)) if r else np.nan for r in rows])
            ids=np.array([r.get('PROFILE_ID','') if r else '' for r in rows],dtype=str)
            crs_key=next((lookup[k.lower()] for k in (stem+'.prj',stem+'_shp.pj4',stem+'.pj4') if k.lower() in lookup),None)
            crs=files[crs_key].decode('utf-8-sig',errors='replace').strip() if crs_key else ''
        elif name.lower().endswith('.csv'):
            reader=csv.DictReader(io.StringIO(files[name].decode('utf-8-sig')))
            if not {'X','Y',value_field}.issubset(set(reader.fieldnames or [])):raise ValueError('CSV требует X,Y,'+value_field)
            rows=list(reader);xy=np.array([[_numeric(r['X']),_numeric(r['Y'])] for r in rows]);zz=np.array([_numeric(r[value_field]) for r in rows]);ids=np.array([r.get('PROFILE_ID','') for r in rows]);crs=''
        else:continue
        text=crs.lower().replace(' ','')
        metric=('+units=m' in text or ('projcs[' in text and ('unit["metre",1' in text or 'unit["meter",1' in text)))
        if not metric and not assume_metric:raise ValueError('Не подтверждены метрические XY для '+name+'. Укажите assume_metric только после проверки системы координат.')
        valid=np.isfinite(xy).all(axis=1)&np.isfinite(zz)&(np.abs(zz)<1e29)
        if nodata is not None:valid &= zz!=nodata
        xy,zz,ids=xy[valid],zz[valid],ids[valid]
        if len(zz)<10:raise ValueError('Недостаточно допустимых точек в '+name)
        unique,inverse,counts=np.unique(xy,axis=0,return_inverse=True,return_counts=True)
        if counts.max()>1:
            low=np.full(len(unique),np.inf);high=np.full(len(unique),-np.inf)
            np.minimum.at(low,inverse,zz);np.maximum.at(high,inverse,zz)
            if np.any(high-low>1e-7):raise ValueError('Противоречащие значения в одинаковых XY: '+name)
            _,first=np.unique(xy,axis=0,return_index=True);first.sort();xy,zz,ids=xy[first],zz[first],ids[first]
        if np.linalg.matrix_rank(xy-xy.mean(axis=0))<2:raise ValueError('Точки лежат на одной прямой: '+name)
        out.append(PointHorizon(Path(name).stem,xy,zz,ids if np.all(ids!='') else None,crs,name,int((~valid).sum())))
    if not out:raise ValueError('В архиве нет точечных горизонтов SHP или CSV')
    if len({s.name.lower() for s in out})!=len(out):raise ValueError('Имена горизонтов должны быть уникальны')
    projections={re.sub(r'\s+','',s.crs) for s in out if s.crs}
    if len(projections)>1:raise ValueError('Разные системы координат. Сначала перепроецируйте горизонты на одну метрическую систему.')
    return out

def coordinates_key(xy):return hashlib.sha256(np.ascontiguousarray(xy).tobytes()).hexdigest()

def order_by_prefix(horizons):
    """Convenient proposal only; Stage2 still requires explicit confirmation."""
    def key(s):
        m=re.match(r'^(\d+)[_ -]',s.name)
        return (-int(m.group(1)),s.name) if m else (0,s.name)
    return sorted(horizons,key=key)
