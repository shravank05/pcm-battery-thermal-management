#!/usr/bin/env python3
"""Reproducible, single-worker battery PCM postprocessing. No solver imports."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import argparse, hashlib, json, math, re, time, gc, traceback, sys
from pathlib import Path
from collections import Counter, defaultdict
from dataclasses import dataclass
import numpy as np
import scipy
import pandas as pd
import yaml
import h5py
import xml.etree.ElementTree as ET
from scipy.optimize import brentq
from scipy.special import erf
from scipy.interpolate import RegularGridInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

DEFAULT_STYLE=dict(paper='#FEFEFA',ink='#242826',secondary='#626862',rules='#D9DCD6',
    colors=['#0072B2','#D55E00','#009E73','#CC79A7','#6F4C9B','#B8860B','#626862'],
    temperature='inferno',fraction='cividis',velocity='viridis',difference='RdBu_r',font='DejaVu Sans',
    dpi=350)
STUDIES={'load':'Heat generation','material':'PCM material','geometry':'Geometry',
    'radial':'Radial clearance','ambient':'Exterior heat transfer','orientation':'Gravity orientation',
    'flow':'Natural convection','latent':'Latent heat','mushy':'Mushy-zone coefficient',
    'width':'Melting interval','stabilization':'Streamline diffusion','duty':'Heating duty'}
HASHES={}
ISSUES=[]
MANIFEST=[]
CFG={}
ARGS=None
BASE=None
OUT=None
STYLE=None

def clean(v):
    if isinstance(v,Path):
        return str(v)
    if isinstance(v,np.generic):
        return clean(v.item())
    if isinstance(v,float) and not math.isfinite(v):
        return None
    if isinstance(v,np.ndarray):
        return clean(v.tolist())
    if isinstance(v,dict):
        return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):
        return [clean(x) for x in v]
    return v
def dump(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(clean(v),indent=2,allow_nan=False)+'\n')
def digest(p):
    p=Path(p).resolve()
    st=p.stat()
    k=(str(p),st.st_size,st.st_mtime_ns)
    if k not in HASHES:
        h=hashlib.sha256()
        with p.open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):
                h.update(b)
        HASHES[k]=h.hexdigest()
    return HASHES[k]
def slug(x):
    return re.sub(r'[^a-z0-9]+','_',str(x).lower()).strip('_')
def issue(where,msg,severity='warning'):
    ISSUES.append(dict(location=str(where),severity=severity,message=str(msg)))
    print(f'{severity.upper()} {where}: {msg}',flush=True)
def memory_gate():
    if not ARGS or ARGS.min_available_mib<=0:
        return
    p=Path('/proc/meminfo')
    if not p.exists():
        return
    waited=False
    while True:
        m=re.search(r'^MemAvailable:\s+(\d+)',p.read_text(),re.M)
        if not m or int(m[1])/1024>=ARGS.min_available_mib:
            return
        if not waited:
            print('Waiting for available RAM before next work unit',flush=True)
            waited=True
        time.sleep(15)
def get(c,path):
    for k in path.split('.'):
        c=c[k]
    return c
def canon(x):
    return json.dumps(clean(x),sort_keys=True,separators=(',',':'))
def eq(x,y):
    return canon(x)==canon(y)
def read_json(p):
    return json.loads(p.read_text())
def phase(c,T):
    m=c['materials']['pcm']
    ph=c['physics']['phase_change']
    w=float(ph['melting_interval_K'])
    tm=float(m['melting_temperature_K'])
    T=np.asarray(T)
    x=np.clip((T-(tm-w/2))/w,0,1)
    if ph['fraction_profile']=='smoothstep':
        f=x*x*(3-2*x)
        I=w*(x**3-.5*x**4)
    elif ph['fraction_profile']=='linear':
        f=x
        I=w*x*x/2
    else:
        raise ValueError('Unknown phase profile')
    return f,I+np.maximum(T-(tm+w/2),0)
def material_key(c):
    return c['materials']['pcm']['name']
def physical(c):
    # Separate factors without relying on run directory names.
    th=dict(c['thermal'])
    load=th.pop('load')
    h=th.pop('convection_coefficient_W_m2K')
    g=th.pop('gravity_m_s2')
    p=dict(c['physics']['phase_change'])
    width=p.pop('melting_interval_K')
    mush=p.pop('mushy_zone_coefficient_kg_m3s')
    pcm=dict(c['materials']['pcm'])
    latent=pcm.pop('latent_heat_J_kg')
    # A material record is an atomic property set; latent magnitude remains part of it except zero-L control.
    name=pcm.pop('name')
    geo=dict(c['geometry'])
    radial=geo.pop('radial_clearance_mm',None)
    # Non-annular geometries are classified as a complete geometry factor, not a radial sweep.
    if geo['kind']!='annular':
        geo=dict(c['geometry'])
        radial=None
    return dict(load=load,material=pcm,material_name=name,latent=latent,geometry=geo,radial=radial,
                ambient=h,orientation=g,flow=c['physics']['flow_enabled'],mushy=mush,width=width,
                stabilization=c['numerics']['heat']['streamline_diffusion'],other_thermal=th,
                other_phase=p,battery=c['materials']['battery'],enclosure=c['materials']['enclosure'],
                coupling=c['numerics']['coupling'],
                other_numerics={**{k:v for k,v in c['numerics'].items() if k not in ('coupling','heat')},
                                'heat':{k:v for k,v in c['numerics']['heat'].items() if k!='streamline_diffusion'}},
                time_policy={k:v for k,v in c['simulation'].items()
                             if k not in ('duration_s','timestep_s','max_timestep_s','min_timestep_s','output_interval_s')})
def compare_physics(a,b):
    x,y=physical(a),physical(b)
    d={k for k in x if not eq(x[k],y[k])}
    if 'material' in d or 'material_name' in d:
        # Zero latent control can also change the record name, but not sensible properties.
        if 'material' not in d and 'latent' in d and (x['latent']==0 or y['latent']==0):
            d.discard('material_name')
        else:
            d-= {'material','material_name','latent'}
            d.add('material')
    if 'geometry' in d:
        d.discard('radial')
    if 'load' in d and (x['load']['mode']=='power_history' or y['load']['mode']=='power_history'):
        d.remove('load')
        d.add('duty')
    return d
@dataclass
class Run:
    path:Path
    id:str
    c:dict
    h:pd.DataFrame
    mesh:dict
    complete:bool
    kind:str='battery'
    summary:dict=None
    @property
    def dt(self):
        return float(self.c['simulation']['timestep_s'] if self.kind=='battery' else self.c['dt'])
    @property
    def duration(self):
        return float(self.c['simulation']['duration_s'] if self.kind=='battery' else self.c['duration'])
    @property
    def cells(self):
        return int(self.mesh.get('cells',0))
    @property
    def nominal(self):
        return float(self.c['mesh']['max_size_mm']) if self.kind=='battery' else np.nan
    @property
    def meshhash(self):
        return digest(self.path/'mesh.msh')
    @property
    def end(self):
        return float(self.h.time_s.iloc[-1])
    @property
    def power(self):
        if self.kind!='battery':
            return np.nan
        l=self.c['thermal']['load']
        mode=l['mode']
        if mode=='constant_power':
            return float(l['power_W'])
        if mode=='constant_volumetric':
            return float(l['power_density_W_m3'])*self.mesh['volume_m3']['1']
        return np.nan
    @property
    def pcm_mass(self):
        return self.mesh['volume_m3']['2']*self.c['materials']['pcm']['reference_density_kg_m3']
    @property
    def threshold(self):
        return self.c['thermal']['operating_temperature_limit_K']
    def sources(self,fields=False):
        names=['case.yaml','benchmark_config.json','history.csv','mesh_summary.json','summary.json','mesh.msh',
               'reference_config.yaml','benchmark_comparison.csv','benchmark_profiles.csv']
        if fields:
            names+=['fields.xdmf','fields.h5']
        return [self.path/n for n in names if (self.path/n).is_file()]


def eligible_directories(root):
    """Find only directories with the expected simulation output metadata."""
    excluded = []
    candidates = []
    for directory, dirs, files in os.walk(root, followlinks=False):
        p = Path(directory)
        keep = []
        for name in sorted(dirs):
            q = p/name
            if q.is_symlink():
                excluded.append(dict(path=str(q.relative_to(root)),reason='symlink; not traversed'))
            else:
                keep.append(name)
        dirs[:] = keep
        names={n for n in files if not (p/n).is_symlink()}
        if not names.intersection({'case.yaml','benchmark_config.json','history.csv'}):
            continue
        if 'benchmark_config.json' in names and 'mesh.msh' in names:
            candidates.append(p)
        elif {'case.yaml','mesh_summary.json','mesh.msh'} <= names:
            candidates.append(p)
        else:
            excluded.append(dict(path=str(p.relative_to(root)),reason='no recognized FEniCSx result signature; no file contents read'))
    dump(OUT/'audit'/'excluded_source_directories.json',excluded)
    return sorted(candidates)

def discover(root):
    runs=[]
    candidates=eligible_directories(root)
    for p in candidates:
        h=p/'history.csv'
        cp=p/'case.yaml'
        bp=p/'benchmark_config.json'
        if not h.is_file():
            issue(p,'Recognized result directory without accepted-step history')
            continue
        if not cp.exists() and not bp.exists():
            issue(p,'No case or benchmark metadata; not included')
            continue
        try:
            kind='battery' if cp.exists() else read_json(bp)['kind']
            c=yaml.safe_load(cp.read_text()) if cp.exists() else read_json(bp)
            s=read_json(p/'summary.json') if (p/'summary.json').exists() else {}
            m=read_json(p/'mesh_summary.json') if (p/'mesh_summary.json').exists() else s
            d=pd.read_csv(h)
            t=d.time_s.to_numpy(float)
            if len(t)<2 or not np.isfinite(t).all() or abs(t[0])>1e-8 or np.any(np.diff(t)<=0):
                raise ValueError('Invalid time history')
            if not np.allclose(d.dt_s.iloc[1:],np.diff(t),rtol=1e-8,atol=1e-8):
                raise ValueError('History dt inconsistent with time')
            dur=c['simulation']['duration_s'] if kind=='battery' else c['duration']
            complete=s.get('status')=='complete' and abs(t[-1]-dur)<1e-6
            if complete:
                if ('accepted_steps' in s and int(s['accepted_steps'])!=len(t)-1) or ('final_time_s' in s and not np.isclose(float(s['final_time_s']),t[-1],rtol=0,atol=1e-6)):
                    complete=False
                    issue(p,'Summary step count or final time disagrees with history','error')
            if not complete:
                issue(p,f'Incomplete or unconfirmed history ending at {t[-1]:g} s')
            if s.get('status')=='complete' and not complete:
                issue(p,'Completion summary disagrees with history','error')
            if kind=='battery':
                needed=['battery_Tmax_K','battery_Tmean_K','battery_Tmin_K','pcm_liquid_fraction','velocity_nodal_max_m_s','velocity_rms_m_s','divergence_rms_s_inv','battery_energy_J','pcm_energy_J','enclosure_energy_J','heat_rejection_W','applied_power_W','input_energy_J','rejected_heat_J','energy_error_J']
                if not np.isfinite(d[needed].to_numpy(float)).all():
                    raise ValueError('Nonfinite required history quantities')
                if ((d.pcm_liquid_fraction < -1e-8)|(d.pcm_liquid_fraction>1+1e-8)).any():
                    raise ValueError('Liquid fraction out of bounds')
                if ((d.battery_Tmax_K<d.battery_Tmean_K-1e-8)|(d.battery_Tmean_K<d.battery_Tmin_K-1e-8)).any():
                    raise ValueError('Battery temperature extrema inconsistent')
            runs.append(Run(p,str(p.relative_to(root)),c,d,m,complete,kind,s))
        except Exception as e:
            issue(p,f'{type(e).__name__}: {e}','error')
    # Config-identical successes are reruns, not independent statistical replicas.
    groups=defaultdict(list)
    for r in runs:
        if r.kind=='battery' and r.complete:
            groups[(canon(r.c),r.meshhash)].append(r)
    selected=[]
    for rr in groups.values():
        selected.append(sorted(rr,key=lambda r:r.id)[0])
        if len(rr)>1:
            issue(rr[0].id,'Duplicate successful configuration and mesh; kept one, no replica confidence interval')
    return runs,selected

def cumulative_power(r,t):
    l=r.c['thermal']['load']
    if l['mode']!='power_history':
        return r.power*t
    a=np.asarray(l['history_s_W'],float)
    knots=np.unique(np.r_[t,a[(a[:,0]>0)&(a[:,0]<t[-1]),0]])
    y=np.interp(knots,a[:,0],a[:,1])
    integ=np.r_[0,np.cumsum(np.diff(knots)*(y[1:]+y[:-1])/2)]
    return np.interp(t,knots,integ)

def crossing(t,y,limit):
    hit=np.flatnonzero(y>=limit)
    if not len(hit):
        return np.nan,True
    i=hit[0]
    return (float(t[0]) if i==0 else float(t[i-1]+(limit-y[i-1])*(t[i]-t[i-1])/(y[i]-y[i-1]))),False

def analyse(r):
    d=r.h.copy()
    t=d.time_s.to_numpy(float)
    dt=np.diff(t)
    E=cumulative_power(r,t)
    P=np.r_[0,np.cumsum(dt*d.applied_power_W.to_numpy()[1:])]
    Q=np.r_[0,np.cumsum(dt*d.heat_rejection_W.to_numpy()[1:])]
    # BE exterior flux integration; compare with recorded cumulative terms independently.
    m=r.c['materials']['pcm']
    L=m['latent_heat_J_kg']
    latent=r.pcm_mass*L*(d.pcm_liquid_fraction-d.pcm_liquid_fraction.iloc[0])
    sensible=d.pcm_energy_J-latent
    balance=d.battery_energy_J+d.pcm_energy_J+d.enclosure_energy_J+Q-E
    d['input_from_load_J']=E
    d['input_from_step_power_J']=P
    d['rejection_from_BE_flux_J']=Q
    d['latent_change_J']=latent
    d['pcm_sensible_change_J']=sensible
    d['recomputed_balance_J']=balance
    d['battery_Tmax_C']=d.battery_Tmax_K-273.15
    d['battery_Tmean_C']=d.battery_Tmean_K-273.15
    d['battery_spread_K']=d.battery_Tmax_K-d.battery_Tmin_K
    d['liquid_fraction_pct']=100*d.pcm_liquid_fraction
    d['speed_max_mm_s']=1000*d.velocity_nodal_max_m_s
    d['speed_rms_mm_s']=1000*d.velocity_rms_m_s
    d['run_id']=r.id
    err=max(np.max(abs(E-d.input_energy_J)),np.max(abs(P-E)),np.max(abs(Q-d.rejected_heat_J)),
            np.max(abs(balance-d.energy_error_J)))
    if err>1e-5*max(1,np.max(abs(E))):
        issue(r.id,f'Independent cumulative history inconsistency {err:g} J','error')
    cross,cens=crossing(t,d.battery_Tmax_K.to_numpy(),r.threshold)
    row=dict(run_id=r.id,complete=r.complete,duration_s=r.duration,end_s=r.end,
        cells=r.cells,mesh_nominal_mm=r.nominal,mesh_h_eff_m=(sum(r.mesh['volume_m3'].values())/r.cells)**(1/3),
        dt_s=r.dt,power_W=r.power,material=material_key(r.c),geometry=r.c['geometry']['kind'],
        radial_mm=r.c['geometry'].get('radial_clearance_mm'),pcm_mass_g=r.pcm_mass*1000,
        initial_fraction=d.pcm_liquid_fraction.iloc[0],final_fraction=d.pcm_liquid_fraction.iloc[-1],
        final_Tmax_C=d.battery_Tmax_C.iloc[-1],peak_Tmax_C=d.battery_Tmax_C.max(),
        final_Tmean_C=d.battery_Tmean_C.iloc[-1],threshold_K=r.threshold,crossing_s=cross,
        right_censored=cens,censor_time_s=r.end if cens else np.nan,
        peak_speed_mm_s=d.speed_max_mm_s.max(),max_divergence_s_inv=d.divergence_rms_s_inv.max(),
        input_J=E[-1],latent_J=latent.iloc[-1],pcm_sensible_J=sensible.iloc[-1],
        battery_J=d.battery_energy_J.iloc[-1],enclosure_J=d.enclosure_energy_J.iloc[-1],rejection_J=Q[-1],
        max_balance_J=np.max(abs(balance)),max_history_disagreement_J=err,mesh_sha256=r.meshhash)
    return d,row

def choose_reference(runs):
    duration=Counter(r.duration for r in runs).most_common(1)[0][0]
    rr=[r for r in runs if r.duration==duration]
    # Find physical configuration with most near-neighbour studies and repeated resolutions.
    freq=Counter(canon(physical(r.c)) for r in rr)
    score=lambda r:(sum(len(compare_physics(r.c,s.c))==1 for s in rr),freq[canon(physical(r.c))])
    # Repeated physical reference configurations are stronger evidence than isolated alternatives.
    mx=max(freq.values())
    candidates=[r for r in rr if freq[canon(physical(r.c))]==mx]
    anchor=max(candidates,key=score)
    family=[r for r in rr if not compare_physics(anchor.c,r.c)]
    def coverage(r):
        return sum(len(compare_physics(r.c,s.c))==1 and r.nominal==s.nominal and r.dt==s.dt for s in rr)
    base=max(family,key=lambda r:(coverage(r),-r.dt,-r.cells))
    return base,family
def comparable(a,b,study):
    if a.duration!=b.duration or a.dt!=b.dt or a.nominal!=b.nominal:
        return False
    if compare_physics(a.c,b.c)!={study}:
        return False
    if any(not eq(a.c['simulation'].get(k),b.c['simulation'].get(k)) for k in ('min_timestep_s','max_timestep_s')):
        return False
    if not eq(a.c['mesh'],b.c['mesh']):
        return False
    # Exact mesh identity for fixed-domain comparisons.
    if study not in ('geometry','radial') and a.meshhash!=b.meshhash:
        return False
    return True
def groups_for(base,rr):
    groups={}
    for key in STUDIES:
        opts=[]
        for r in rr:
            if not compare_physics(base.c,r.c) and r.duration==base.duration:
                ss=[s for s in rr if comparable(r,s,key)]
                if ss:
                    opts.append((r,ss))
        if opts:
            # Main screening reference whenever available, otherwise most complete matched study.
            r,ss=max(opts,key=lambda z:(len(z[1]),z[0].id==base.id,-z[0].dt,z[0].cells))
            groups[key]=[r]+ss
        else:
            issue('study/'+key,'No matched comparison discovered')
    return groups
def display_material(r):
    n=material_key(r.c)
    # Strip provenance suffixes only for visible legends; full strings in CSV and metadata.
    n=re.sub(r'_Faden\d+_constant_properties$','',n)
    n=re.sub(r'_approximate_screening$',' (screening)',n)
    return n.replace('_',' ')
def label(r,key):
    c=r.c
    if key=='load':
        return f'{r.power:g} W'
    if key=='material':
        return display_material(r)
    if key=='geometry':
        return c['geometry']['kind'].replace('_',' ').capitalize()
    if key=='radial':
        return f"{c['geometry']['radial_clearance_mm']:g} mm"
    if key=='ambient':
        return f"h = {c['thermal']['convection_coefficient_W_m2K']:g}"
    if key=='orientation':
        return 'Axial gravity' if abs(c['thermal']['gravity_m_s2'][2])>0 else 'Transverse gravity'
    if key=='flow':
        return 'Coupled convection' if c['physics']['flow_enabled'] else 'Conduction only'
    if key=='latent':
        return 'Latent storage' if c['materials']['pcm']['latent_heat_J_kg']>0 else 'Zero latent heat'
    if key=='mushy':
        return f"A = {c['physics']['phase_change']['mushy_zone_coefficient_kg_m3s']:g}"
    if key=='width':
        return f"{c['physics']['phase_change']['melting_interval_K']:g} K"
    if key=='stabilization':
        return f"{c['numerics']['heat']['streamline_diffusion']:g}"
    if key=='duty':
        return 'Pulse/rest' if c['thermal']['load']['mode']=='power_history' else 'Constant power'
    return r.id
def apply_style():
    plt.rcParams.update({'font.family':STYLE['font'],'font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':STYLE['secondary'],
        'axes.labelcolor':STYLE['ink'],'xtick.color':STYLE['ink'],'ytick.color':STYLE['ink'],
        'text.color':STYLE['ink'],'figure.facecolor':STYLE['paper'],'axes.facecolor':STYLE['paper'],
        'savefig.facecolor':STYLE['paper'],'grid.color':STYLE['rules'],'grid.linewidth':.5,
        'pdf.fonttype':42,'svg.fonttype':'none','legend.frameon':False,'lines.linewidth':1.4})
def style_axis(ax):
    ax.grid(axis='y',alpha=.65)
    ax.set_axisbelow(True)
def legend(ax):
    ax.legend(fontsize=8,loc='best')
def source_meta(runs,fields=False,extra=()):
    files=set(Path(p).resolve() for r in runs for p in r.sources(fields))|set(Path(p).resolve() for p in extra)
    return [{'path':str(p),'sha256':digest(p)} for p in sorted(files) if p.is_file()]
def emit(fig,name,data,runs,meta=None,fields=False,extra=(),sidecars=None,vector=True):
    if any(not r.complete for r in runs):
        plt.close(fig)
        raise ValueError('Cannot plot an incomplete source run')
    folder=OUT/'components'
    folder.mkdir(parents=True,exist_ok=True)
    stem=folder/name
    df=pd.DataFrame(data)
    df.to_csv(stem.with_suffix('.csv'),index=False)
    outputs=[stem.with_suffix('.csv')]
    for key,table in (sidecars or {}).items():
        p=folder/f'{name}_{key}.csv'
        pd.DataFrame(table).to_csv(p,index=False)
        outputs.append(p)
    # Record the plotted axes and series with the source hashes.
    axes_key=[]
    for ax in fig.axes:
        axes_key.append(dict(xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel(),
            xlim=list(ax.get_xlim()), ylim=list(ax.get_ylim()),
            series=[dict(label=line.get_label(), color=matplotlib.colors.to_hex(line.get_color()),
                         linestyle=line.get_linestyle()) for line in ax.lines
                    if not line.get_label().startswith('_')]))
    fig.savefig(stem.with_suffix('.png'),dpi=STYLE['dpi'],bbox_inches='tight',pad_inches=.06)
    outputs.append(stem.with_suffix('.png'))
    plt.close(fig)
    md=dict(figure=name,source_runs=[r.id for r in runs],source_files=source_meta(runs,fields,extra),
        settings=STYLE,analysis=meta or {},axes=axes_key,run_parameters={r.id:r.c for r in runs},
        software={'python':sys.version.split()[0],'numpy':np.__version__,'scipy':scipy.__version__,'pandas':pd.__version__,'matplotlib':matplotlib.__version__,'h5py':h5py.__version__},
        data_outputs=[{'path':p.name,'sha256':digest(p)} for p in outputs],
        script_sha256=digest(Path(__file__)))
    dump(stem.with_suffix('.meta.json'),md)
    MANIFEST.append(dict(figure=name,metadata=str(stem.with_suffix('.meta.json').relative_to(OUT))))
    print('FIGURE',name,flush=True)
    gc.collect()
def safe(name,fn,*a,**kw):
    try:
        memory_gate()
        return fn(*a,**kw)
    except Exception as e:
        issue(name,f'{type(e).__name__}: {e}\n{traceback.format_exc()}','error')
        plt.close('all')
    finally:
        gc.collect()
def history_plot(rr,key,metric,ylabel,name,threshold=False):
    fig,ax=plt.subplots(figsize=(5.5,3.15),layout='constrained')
    tables=[]
    for i,r in enumerate(rr):
        d=DATA[r.id]
        lab=label(r,key)
        ax.plot(d.time_s/60,d[metric],label=lab,color=STYLE['colors'][i%len(STYLE['colors'])],
                linestyle=['-','--','-.',':'][i%4])
        tables.append(pd.DataFrame(dict(run_id=r.id,series=lab,time_s=d.time_s,value=d[metric])))
    if threshold:
        limits=set(r.threshold for r in rr)
        if len(limits)==1:
            lim=limits.pop()-273.15
            ax.axhline(lim,color=STYLE['ink'],ls=':',label=f'{lim:g} °C criterion')
        else:
            issue(name,'Different temperature thresholds; reference line omitted')
    ax.set(xlabel='Time [min]',ylabel=ylabel)
    style_axis(ax)
    legend(ax)
    emit(fig,name,pd.concat(tables),rr,dict(metric=metric,threshold_K=[r.threshold for r in rr] if threshold else None,matching='same duration, nominal mesh/time step, exact mesh for fixed geometry'))
def metric_bars(rr,key,metric,ylabel,name):
    fig,ax=plt.subplots(figsize=(5.6,3.3),layout='constrained')
    vals=[ROWS[r.id][metric] for r in rr]
    labs=[label(r,key) for r in rr]
    ax.bar(np.arange(len(rr)),vals,color=[STYLE['colors'][i%len(STYLE['colors'])] for i in range(len(rr))])
    ax.set_xticks(np.arange(len(rr)),labs,rotation=18,ha='right')
    ax.set_ylabel(ylabel)
    style_axis(ax)
    emit(fig,name,[dict(run_id=r.id,series=l,metric=metric,value=v) for r,l,v in zip(rr,labs,vals)],rr)
def energy_plot(r):
    d=DATA[r.id]
    fig,ax=plt.subplots(figsize=(5.6,3.4),layout='constrained')
    cols=['battery_energy_J','pcm_sensible_change_J','latent_change_J','enclosure_energy_J','rejection_from_BE_flux_J']
    names=['Battery sensible','PCM sensible','PCM latent','Enclosure sensible','Rejected heat']
    # Signed storage changes are shown as curves rather than misleading stacked positive areas.
    for i,(col,lab) in enumerate(zip(cols,names)):
        if np.max(abs(d[col]))>1e-12:
            ax.plot(d.time_s/60,d[col],label=lab,color=STYLE['colors'][i])
    ax.plot(d.time_s/60,d.input_from_load_J,'--',color=STYLE['ink'],label='Supplied heat')
    ax.set(xlabel='Time [min]',ylabel='Energy change [J]')
    style_axis(ax)
    legend(ax)
    emit(fig,'thermal_energy_partition',d[['time_s','input_from_load_J',*cols,'recomputed_balance_J']], [r],
        dict(equations='latent=rho V L (f-f0); PCM sensible=PCM enthalpy change-latent; rejection=sum(dt*q_end); input=integral prescribed power'))
def design_plots(groups):
    if 'radial' in groups:
        rr=sorted(groups['radial'],key=lambda r:r.c['geometry']['radial_clearance_mm'])
        tab=pd.DataFrame([ROWS[r.id] for r in rr])
        fig,ax=plt.subplots(1,2,figsize=(7.0,3.0),layout='constrained')
        ax[0].plot(tab.radial_mm,tab.final_Tmax_C,'o-',color=STYLE['colors'][0])
        ax[1].plot(tab.radial_mm,tab.pcm_mass_g,'s-',color=STYLE['colors'][1])
        ax[0].set(xlabel='Radial clearance [mm]',ylabel='Final maximum temperature [°C]')
        ax[1].set(xlabel='Radial clearance [mm]',ylabel='PCM mass [g]')
        for a in ax:
            style_axis(a)
        emit(fig,'pcm_thickness_temperature_mass_tradeoff',tab,rr,dict(no_global_optimum=True))
    if 'load' in groups:
        rr=sorted([r for r in groups['load'] if np.isfinite(r.power)],key=lambda r:r.power)
        tab=pd.DataFrame([ROWS[r.id] for r in rr])
        fig,ax=plt.subplots(figsize=(5.5,3.15),layout='constrained')
        ax.plot(tab.power_W,tab.peak_Tmax_C,'o-',color=STYLE['colors'][0])
        lim=rr[0].threshold-273.15
        ax.axhline(lim,ls=':',color=STYLE['ink'])
        brackets=[]
        for i in range(len(tab)-1):
            a,b=tab.iloc[i],tab.iloc[i+1]
            if a.peak_Tmax_C<lim<=b.peak_Tmax_C:
                p=a.power_W+(lim-a.peak_Tmax_C)*(b.power_W-a.power_W)/(b.peak_Tmax_C-a.peak_Tmax_C)
                brackets.append(dict(lower_W=a.power_W,upper_W=b.power_W,linear_interpolated_W=p))
                ax.plot(p,lim,'x',color=STYLE['colors'][1])
        ax.set(xlabel='Heat generation [W]',ylabel='Peak battery temperature [°C]')
        style_axis(ax)
        emit(fig,'finite_duration_operating_load_envelope',tab,rr,dict(threshold_C=lim,brackets=brackets,model='piecewise linear interpolation of peak values, not steady-state limit'),sidecars={'threshold_brackets':brackets})
def refinement(family):
    # Exact matching physics; group by nominal dt for spatial and actual mesh hash for temporal.
    sg=defaultdict(list)
    tg=defaultdict(list)
    for r in family:
        sg[r.dt].append(r)
        tg[r.meshhash].append(r)
    for dt,rr in sg.items():
        if len({r.cells for r in rr})<2:
            continue
        rr=sorted(rr,key=lambda r:r.cells)
        tab=pd.DataFrame([ROWS[r.id] for r in rr])
        fig,ax=plt.subplots(1,2,figsize=(7,3),layout='constrained')
        for a,col,yl in [(ax[0],'final_Tmax_C','Final maximum temperature [°C]'),(ax[1],'final_fraction','Final liquid fraction [–]')]:
            a.plot(tab.cells,tab[col],'o-',color=STYLE['colors'][0])
            a.set(xlabel='Tetrahedra',ylabel=yl)
            style_axis(a)
        gci=[]
        if len(rr)>=3:
            # Last three distinct meshes, fine to coarse. Generalized monotonic Richardson.
            finest=sorted({r.cells:r for r in rr}.values(),key=lambda r:-r.cells)[:3]
            h=np.array([ROWS[r.id]['mesh_h_eff_m'] for r in finest])
            for col in ('final_Tmax_C','final_fraction'):
                v=np.array([ROWS[r.id][col] for r in finest])
                d21=v[1]-v[0]
                d32=v[2]-v[1]
                result=dict(metric=col,run_fine=finest[0].id,run_medium=finest[1].id,run_coarse=finest[2].id,
                            h1_m=h[0],h2_m=h[1],h3_m=h[2],r21=h[1]/h[0],r32=h[2]/h[1],v1=v[0],v2=v[1],v3=v[2])
                try:
                    if d21*d32<=0 or min(h[1]/h[0],h[2]/h[1])<=1:
                        raise ValueError('non-monotonic or degenerate')
                    r21=h[1]/h[0]
                    r32=h[2]/h[1]
                    fun=lambda p:r21**p*np.expm1(p*np.log(r32))/np.expm1(p*np.log(r21))-d32/d21
                    p=brentq(fun,.001,20)
                    ext=v[0]+(v[0]-v[1])/np.expm1(p*np.log(r21))
                    u=1.25*abs(d21)/np.expm1(p*np.log(r21))
                    denom=abs(v[0]+273.15) if col=='final_Tmax_C' else abs(v[0])
                    result.update(observed_order=p,richardson_extrapolated=ext,GCI_fine_absolute=u,
                                  GCI_fine_relative_pct=100*u/denom if denom>0 else np.nan,
                                  relative_normalization='absolute Kelvin' if col=='final_Tmax_C' else 'fine liquid fraction',status='conditional estimate; asymptotic regime not established')
                except Exception as e:
                    result.update(status=f'not reported: {e}')
                gci.append(result)
        # Common accepted-step time union; interpolation only over shared range.
        diffs=[]
        for a,b in zip(rr[:-1],rr[1:]):
            t=np.unique(np.r_[a.h.time_s,b.h.time_s])
            t=t[t<=min(a.end,b.end)]
            diffs.append(dict(coarse=a.id,fine=b.id,max_transient_T_difference_K=np.max(abs(np.interp(t,a.h.time_s,a.h.battery_Tmax_K)-np.interp(t,b.h.time_s,b.h.battery_Tmax_K))),
                max_transient_fraction_difference_pp=100*np.max(abs(np.interp(t,a.h.time_s,a.h.pcm_liquid_fraction)-np.interp(t,b.h.time_s,b.h.pcm_liquid_fraction)))))
        emit(fig,f'spatial_refinement_dt_{slug(dt)}_s',tab,rr,
            dict(h_eff='(total mesh volume / tetrahedra)^(1/3)',GCI='monotonic unequal-ratio Richardson; absolute uncertainty, Fs=1.25; no mesh-independence claim',spatial_temperature_target_K=.5),
            sidecars={'gci':gci,'transient_differences':diffs})
    for mh,rr in tg.items():
        if len({r.dt for r in rr})<2:
            continue
        rr=sorted(rr,key=lambda r:r.dt,reverse=True)
        fig,ax=plt.subplots(figsize=(5.5,3.2),layout='constrained')
        tables=[]
        diffs=[]
        for i,r in enumerate(rr):
            ax.plot(r.h.time_s/60,r.h.battery_Tmax_K-273.15,label=f'{r.dt:g} s',color=STYLE['colors'][i%len(STYLE['colors'])],ls=['-','--',':'][i%3])
            tables.append(pd.DataFrame(dict(run_id=r.id,time_s=r.h.time_s,Tmax_C=r.h.battery_Tmax_K-273.15,dt_s=r.dt)))
        for a,b in zip(rr[:-1],rr[1:]):
            t=np.unique(np.r_[a.h.time_s,b.h.time_s])
            t=t[t<=min(a.end,b.end)]
            diffs.append(dict(coarse=a.id,fine=b.id,max_transient_T_difference_K=np.max(abs(np.interp(t,a.h.time_s,a.h.battery_Tmax_K)-np.interp(t,b.h.time_s,b.h.battery_Tmax_K))),
                              max_transient_fraction_difference_pp=100*np.max(abs(np.interp(t,a.h.time_s,a.h.pcm_liquid_fraction)-np.interp(t,b.h.time_s,b.h.pcm_liquid_fraction)))))
        ax.set(xlabel='Time [min]',ylabel='Maximum battery temperature [°C]')
        style_axis(ax)
        legend(ax)
        emit(fig,f'temporal_refinement_{rr[0].cells}_cells',pd.concat(tables),rr,dict(temporal_temperature_target_K=.25),sidecars={'transient_differences':diffs})

DATA={}
ROWS={}

# XDMF is authoritative for time-to-HDF5 dataset mapping. Material tag topology
# is joined by sorted vertex IDs, not assumed to be in the same cell order.
class Fields:
    def __init__(self,r):
        self.r=r
        self.path=r.path/'fields.xdmf'
        self.tree=ET.parse(self.path)
        self.root=self.tree.getroot()
        self.grid={g.attrib['Name']:g for g in self.root.findall('./Domain/Grid')}
        self.files={}
        def read(di):
            fn,key=di.text.strip().split(':',1)
            p=self.path.parent/fn
            if p not in self.files:
                self.files[p]=h5py.File(p,'r')
            return self.files[p][key][...]
        self.read=read
        try:
            m=self.grid['mesh']
            self.xyz=read(m.find('Geometry/DataItem'))
            self.tet=read(m.find('Topology/DataItem')).astype(np.int64)
            tag=self.grid['material_id']
            tc=read(tag.find('Topology/DataItem')).astype(np.int64)
            vals=read(tag.find('Attribute/DataItem')).ravel()
            self.tags=self.join_tags(self.tet,tc,vals)
            if not np.isin(self.tags,[1,2,3]).all():
                raise ValueError('Unknown region tag')
            if self.tet.shape[1]!=4 or self.xyz.shape[1]!=3:
                raise ValueError('Expected linear 3D tetrahedra')
            q=self.xyz[self.tet]
            self.volume=np.abs(np.linalg.det(q[:,1:]-q[:,:1]))/6
            if not np.isfinite(q).all() or np.any(self.volume<=0):
                raise ValueError('Degenerate mesh')
            if r.kind=='battery':
                for k,v in r.mesh['volume_m3'].items():
                    actual=self.volume[self.tags==int(k)].sum()
                    if not np.isclose(actual,v,rtol=1e-8,atol=1e-14):
                        raise ValueError(f'Material {k} volume mismatch {actual} vs {v}')
            self.times={}
            for key in ('Temperature_K','Velocity_m_s','Liquid_fraction_from_temperature'):
                self.times[key]={float(g.find('Time').attrib['Value']):g.find('Attribute/DataItem') for g in self.grid[key].findall('Grid')}
            time_sets=[set(x) for x in self.times.values()]
            if any(x!=time_sets[0] for x in time_sets[1:]):
                raise ValueError('Field time grids disagree across temperature, velocity and liquid fraction')
            self.t=np.array(sorted(time_sets[0]))
            if not len(self.t):
                raise ValueError('No aligned field frames')
            if r.complete and abs(self.t[-1]-r.duration)>1e-6:
                raise ValueError('Missing final field despite completion')
        except BaseException:
            self.close()
            raise
    @staticmethod
    def join_tags(a,b,v):
        if len(a)!=len(b) or len(b)!=len(v):
            raise ValueError('Incomplete material tag topology')
        aa=np.sort(a,axis=1)
        bb=np.sort(b,axis=1)
        ia=np.lexsort(aa.T[::-1])
        ib=np.lexsort(bb.T[::-1])
        if not np.array_equal(aa[ia],bb[ib]):
            raise ValueError('Material and mesh connectivity mismatch')
        tags=np.empty(len(a),dtype=int)
        tags[ia]=v[ib]
        return tags
    def at(self,t):
        idx=np.where(np.isclose(self.t,t,rtol=0,atol=1e-7))[0]
        if not len(idx):
            raise ValueError(f'No exact field snapshot at {t} s')
        t=float(self.t[idx[0]])
        T=self.read(self.times['Temperature_K'][t]).reshape(-1)
        U=self.read(self.times['Velocity_m_s'][t])
        F=self.read(self.times['Liquid_fraction_from_temperature'][t]).reshape(-1)
        if T.shape!=(len(self.xyz),) or U.shape!=(len(T),3) or F.shape!=T.shape or not all(np.isfinite(a).all() for a in (T,U,F)):
            raise ValueError('Invalid nodal field size or nonfinite data')
        if self.r.kind=='battery' and not np.allclose(F,phase(self.r.c,T)[0],atol=1e-8,rtol=1e-8):
            raise ValueError('Exported nodal phase fraction disagrees with constitutive law')
        return T,U,F
    def close(self):
        for f in self.files.values():
            f.close()
        self.files.clear()
    def __enter__(self):
        return self
    def __exit__(self,*a):
        self.close()

def tet_quadrature(n):
    # Duffy map from unit cube to reference tetrahedron; weights normalized to physical tetra volume.
    a,w=np.polynomial.legendre.leggauss(n)
    a=(a+1)/2
    w=w/2
    u,v,z=np.meshgrid(a,a,a,indexing='ij')
    W=np.einsum('i,j,k->ijk',w,w,w)
    B=np.stack([1-u-(1-u)*v-(1-u)*(1-v)*z,u,(1-u)*v,(1-u)*(1-v)*z],axis=-1).reshape(-1,4)
    W=(6*W*(1-u)**2*(1-v)).ravel()
    return B,W
def field_integral(F,T,U,n):
    r=F.r
    m=r.c['materials']['pcm']
    rho=m['reference_density_kg_m3']
    ref=r.c['thermal']['initial_temperature_K']
    f0,I0=phase(r.c,ref)
    B,W=tet_quadrature(n)
    bat=F.tags==1
    pcm=F.tags==2
    enc=F.tags==3
    tcell=T[F.tet]
    V=F.volume
    mean=tcell.mean(axis=1)
    batvol=V[bat].sum()
    pcmvol=V[pcm].sum()
    Ebat=np.dot(V[bat],mean[bat]-ref)*r.c['materials']['battery']['density_kg_m3']*r.c['materials']['battery']['cp_J_kgK']
    Eenc=np.dot(V[enc],mean[enc]-ref)*r.c['materials']['enclosure']['density_kg_m3']*r.c['materials']['enclosure']['cp_J_kgK']
    tt=tcell[pcm]
    vv=V[pcm]
    Epcm=0.
    fsum=0.
    sensible=0.
    for i in range(0,len(tt),2048):
        a=tt[i:i+2048]@B.T
        ff,I=phase(r.c,a)
        s=m['solid_cp_J_kgK']*(a-ref)+(m['liquid_cp_J_kgK']-m['solid_cp_J_kgK'])*(I-I0)
        v=vv[i:i+2048]
        fsum+=np.dot(v,ff@W)
        sensible+=rho*np.dot(v,s@W)
    Epcm=sensible+rho*m['latent_heat_J_kg']*(fsum-pcmvol*f0)
    # Exact tetra integration of |P1 vector|^2; not native P2.
    u=U[F.tet[pcm]]
    sq=(np.sum(u*u,axis=(1,2))+np.sum(u.sum(axis=1)**2,axis=1))/20
    return dict(battery_Tmax_K=T[np.unique(F.tet[bat])].max(),battery_Tmean_K=np.dot(V[bat],mean[bat])/batvol,
        pcm_liquid_fraction=fsum/pcmvol,battery_energy_J=Ebat,pcm_energy_J=Epcm,enclosure_energy_J=Eenc,
        velocity_P1_rms_m_s=np.sqrt(np.dot(vv,sq)/pcmvol),pcm_sensible_J=sensible)
def audit_fields(r):
    with Fields(r) as F:
        tt=F.t if ARGS.all_field_frames else F.t[np.unique([0,len(F.t)//2,len(F.t)-1])]
        rows=[]
        for t in tt:
            memory_gate()
            T,U,_=F.at(t)
            a=field_integral(F,T,U,ARGS.quadrature)
            h=r.h.iloc[int(np.argmin(abs(r.h.time_s-t)))]
            if abs(h.time_s-t)>1e-6:
                raise ValueError('No matching accepted history step')
            row=dict(run_id=r.id,time_s=t,**a)
            for k in ('battery_Tmax_K','battery_Tmean_K','pcm_liquid_fraction','battery_energy_J','pcm_energy_J','enclosure_energy_J'):
                row['native_'+k]=h[k]
                row['difference_'+k]=a[k]-h[k]
            row['native_P2_velocity_rms_m_s']=h.velocity_rms_m_s
            # Independent quadrature may differ near phase-law knots. Flag, never replace native diagnostics.
            if abs(row['difference_pcm_liquid_fraction'])>1e-3 or abs(row['difference_pcm_energy_J'])>max(.1,1e-3*abs(h.pcm_energy_J)):
                issue(r.id,f'Independent field integration discrepancy at {t:g} s; see audit CSV')
            rows.append(row)
        return rows

EDGES=((0,1),(0,2),(0,3),(1,2),(1,3),(2,3))
def plane_cut(F,T,U,axis=1,value=None):
    # Exact P1 plane intersections on each tetra; independent per-region tessellation.
    if value is None:
        value=(F.xyz[:,axis].min()+F.xyz[:,axis].max())/2
    # Tiny shift avoids coincident internal faces, recorded in metadata.
    value+=1e-10
    ij=[i for i in range(3) if i!=axis]
    x=F.xyz
    z=x[:,axis]-value
    zz=z[F.tet]
    hit=np.flatnonzero((zz.min(axis=1)<0)&(zz.max(axis=1)>0))
    pts=[]
    faces=[]
    tags=[]
    for k in hit:
        ids=F.tet[k]
        d=z[ids]
        pp=[]
        for i,j in EDGES:
            if d[i]*d[j]<0:
                a=d[i]/(d[i]-d[j])
                ii,jj=ids[i],ids[j]
                pp.append(np.r_[(1-a)*x[ii]+a*x[jj],(1-a)*T[ii]+a*T[jj],(1-a)*U[ii]+a*U[jj]])
        if len(pp)<3:
            continue
        p=np.array(pp)
        uv=p[:,ij]
        angle=np.arctan2(uv[:,1]-uv[:,1].mean(),uv[:,0]-uv[:,0].mean())
        p=p[np.argsort(angle)]
        start=len(pts)
        pts.extend(p)
        for j in range(1,len(p)-1):
            faces.append([start,start+j,start+j+1])
            tags.append(F.tags[k])
    p=np.asarray(pts)
    tr=np.asarray(faces,dtype=int)
    tags=np.asarray(tags)
    if not len(tr):
        raise ValueError('Empty slice')
    # Deduplicate shared coordinates to permit topological interpolation across triangles.
    _,idx,inv=np.unique(np.round(p[:,:3],12),axis=0,return_index=True,return_inverse=True)
    p=p[idx]
    tr=inv[tr]
    keep=np.array([len(set(x))==3 for x in tr])
    tr=tr[keep]
    tags=tags[keep]
    f=phase(F.r.c,p[:,3])[0]
    return dict(points=p,tri=tr,tags=tags,fraction=f,axis=axis,plane_m=value,ij=ij)
def frame_select(r,mode='progress'):
    with Fields(r) as f:
        if mode=='final':
            return [float(f.t[-1])]
        lf=np.interp(f.t,r.h.time_s,r.h.pcm_liquid_fraction)
        targets=np.linspace(lf[0],lf[-1],5)[1:-1] # three increasing intermediate fractions
        idx=[int(np.argmin(abs(lf-a))) for a in targets]
        return [float(f.t[i]) for i in sorted(set(idx))]
def get_slice(r,t,axis=1):
    with Fields(r) as F:
        T,U,_=F.at(t)
        return plane_cut(F,T,U,axis)
def slice_tables(cuts,rr,tt):
    points=[]
    faces=[]
    for j,(s,r,t) in enumerate(zip(cuts,rr,tt)):
        p=s['points']
        n=len(p)
        a=pd.DataFrame(p,columns=['x_m','y_m','z_m','temperature_K','u_m_s','v_m_s','w_m_s'])
        a['fraction_from_temperature']=s['fraction']
        a['vertex']=np.arange(n)
        a['panel']=j
        a['time_s']=t
        a['run_id']=r.id
        b=pd.DataFrame(s['tri'],columns=['v0','v1','v2'])
        b['material_id']=s['tags']
        b['panel']=j
        points.append(a)
        faces.append(b)
    return pd.concat(points,ignore_index=True),pd.concat(faces,ignore_index=True)
def cut_axes(ax,s):
    p=s['points']
    ij=s['ij']
    ax.set_aspect('equal')
    ax.set_xlim(p[:,ij[0]].min()*1000,p[:,ij[0]].max()*1000)
    ax.set_ylim(p[:,ij[1]].min()*1000,p[:,ij[1]].max()*1000)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
def cut_plot(ax,s,quantity,norm,cmap):
    p=s['points']
    ij=s['ij']
    tri=s['tri']
    tags=s['tags']
    x=p[:,ij[0]]*1000
    y=p[:,ij[1]]*1000
    z=p[:,3]-273.15 if quantity=='temperature' else s['fraction'] if quantity=='fraction' else np.linalg.norm(p[:,4:7],axis=1)*1000
    if quantity=='temperature':
        mask=np.ones(len(tri),bool)
    else:
        mask=tags==2
    tc=tri[mask]
    if quantity=='velocity':
        pcm=tri[tags==2]
        if len(pcm):
            ax.add_collection(PolyCollection(np.stack((x[pcm],y[pcm]),axis=-1),facecolors=STYLE['rules'],edgecolors='none',antialiaseds=False))
        # Liquid support is clipped conservatively: show only triangles whose vertices are all at least 0.5 liquid.
        tc=tc[np.all(s['fraction'][tc]>=.5,axis=1)]
    if len(tc):
        ax.tripcolor(x,y,tc,z,shading='gouraud',cmap=cmap,norm=norm)
    if quantity!='temperature':
        solids=tri[tags!=2]
        if len(solids):
            ax.add_collection(PolyCollection(np.stack((x[solids],y[solids]),axis=-1),facecolors=STYLE['rules'],edgecolors='none',antialiaseds=False))
    pcm=tri[tags==2]
    if len(pcm) and np.min(s['fraction'][pcm])<.5<np.max(s['fraction'][pcm]):
        # f=.5 is equivalent to T=Tm; exact on P1 cuts if use temperature.
        try:
            # The front must remain visible on both dark and bright temperatures.
            from matplotlib import patheffects
            cs=ax.tricontour(x,y,pcm,p[:,3],levels=[s['melting_temperature_K']],
                             colors=STYLE['paper'] if quantity=='temperature' else STYLE['ink'],
                             linewidths=.85,linestyles='--' if quantity=='temperature' else '-')
            if quantity=='temperature':
                if hasattr(cs,'set_path_effects'):
                    cs.set_path_effects([patheffects.Stroke(linewidth=1.5,foreground=STYLE['ink']),patheffects.Normal()])
                else:
                    for cc in cs.collections:
                        cc.set_path_effects([patheffects.Stroke(linewidth=1.5,foreground=STYLE['ink']),patheffects.Normal()])
        except ValueError as e:
            issue('slice contour',f'Cannot draw melt contour: {e}')
    cut_axes(ax,s)
def liquid_grid(s,n=100):
    p=s['points']
    ij=s['ij']
    tri=s['tri'][s['tags']==2]
    x=p[:,ij[0]]*1000
    y=p[:,ij[1]]*1000
    if not len(tri):
        raise ValueError('No PCM slice')
    tr=mtri.Triangulation(x,y,tri)
    xi=np.linspace(x.min(),x.max(),n)
    yi=np.linspace(y.min(),y.max(),max(n,int(n*(y.max()-y.min())/max(x.max()-x.min(),1e-12))))
    # Cap grid memory for tall thin cells.
    if len(yi)>300:
        yi=np.linspace(y.min(),y.max(),300)
    X,Y=np.meshgrid(xi,yi)
    T=mtri.LinearTriInterpolator(tr,p[:,3])(X,Y)
    U=mtri.LinearTriInterpolator(tr,p[:,4+ij[0]]*1000)(X,Y)
    V=mtri.LinearTriInterpolator(tr,p[:,4+ij[1]]*1000)(X,Y)
    mask=np.ma.getmaskarray(T)|np.ma.getmaskarray(U)|np.ma.getmaskarray(V)|(T.filled(-np.inf)<s['melting_temperature_K'])
    return xi,yi,np.ma.array(U,mask=mask),np.ma.array(V,mask=mask)
def slices_figure(rr,tt,name,quantities=('temperature','fraction','velocity'),axis=1,flow_overlay=False):
    if len(rr)!=len(tt):
        raise ValueError('Field panel mismatch')
    cuts=[]
    for r,t in zip(rr,tt):
        s=get_slice(r,t,axis)
        s['melting_temperature_K']=r.c['materials']['pcm']['melting_temperature_K']
        cuts.append(s)
    fig,ax=plt.subplots(len(quantities),len(rr),figsize=(max(3.4,2.65*len(rr)),4.0*len(quantities)),squeeze=False,layout='constrained')
    lims={}
    grids=[]
    stream_segments=[]
    for row,q in enumerate(quantities):
        if q=='temperature':
            vals=np.concatenate([s['points'][:,3]-273.15 for s in cuts])
            norm=Normalize(vals.min(),max(vals.max(),vals.min()+1e-8))
            cmap=STYLE['temperature']
            unit='Temperature [°C]'
        elif q=='fraction':
            norm=Normalize(0,1)
            cmap=STYLE['fraction']
            unit='Liquid fraction [–]'
        else:
            vals=np.concatenate([np.linalg.norm(s['points'][s['fraction']>=.5,4:7],axis=1)*1000 for s in cuts])
            norm=Normalize(0,max(vals.max() if len(vals) else 0,1e-12))
            cmap=STYLE['velocity']
            unit='Exported speed [mm/s]'
        lims[q]=[norm.vmin,norm.vmax]
        for j,s in enumerate(cuts):
            a=ax[row,j]
            cut_plot(a,s,q,norm,cmap)
            if row==0:
                a.set_title(f'{tt[j]/60:g} min' if len({r.id for r in rr})==1 else label(rr[j],'flow') if flow_overlay else rr[j].id.replace('_',' '))
            if q=='velocity' or (q=='temperature' and flow_overlay):
                try:
                    xi,yi,u,v=liquid_grid(s)
                    X,Y=np.meshgrid(xi,yi)
                    speed=np.hypot(u,v)
                    # streamlines integrated only on valid liquid PCM support, no extrapolation
                    if u.count() and float(np.ma.max(speed))>1e-10:
                        st=a.streamplot(xi,yi,u,v,color=STYLE['paper'],density=1.35,linewidth=.85,arrowsize=.95)
                        for k,seg in enumerate(st.lines.get_segments()):
                            for l,(xx,yy) in enumerate(seg):
                                stream_segments.append(dict(panel=j,quantity=q,segment=k,vertex=l,x_mm=xx,z_mm=yy))
                    grids.append(pd.DataFrame(dict(panel=j,quantity=q,x_mm=X.ravel(),second_coordinate_mm=Y.ravel(),u_inplane_mm_s=u.filled(np.nan).ravel(),v_inplane_mm_s=v.filled(np.nan).ravel(),valid=(~np.ma.getmaskarray(u)).ravel())))
                except Exception as e:
                    issue(name,f'Streamline interpolation panel {j}: {e}')
        # All matched panels share physical extent, including different geometry sizes.
        lo=np.min([s['points'][:,s['ij']].min(axis=0) for s in cuts],axis=0)*1000
        hi=np.max([s['points'][:,s['ij']].max(axis=0) for s in cuts],axis=0)*1000
        for a in ax[row]:
            a.set_xlim(lo[0],hi[0])
            a.set_ylim(lo[1],hi[1])
        sm=ScalarMappable(norm=norm,cmap=cmap)
        cb=fig.colorbar(sm,ax=list(ax[row]),fraction=.045,pad=.025)
        cb.set_label(unit)
    pts,tri=slice_tables(cuts,rr,tt)
    side={'triangles':tri}
    if grids:
        side['streamline_grid']=pd.concat(grids)
    if stream_segments:
        side['streamline_segments']=stream_segments
    emit(fig,name,pts,rr,dict(panel_order=[dict(run_id=r.id,time_s=t,slice_axis=axis,slice_coordinate_m=s['plane_m']) for r,t,s in zip(rr,tt,cuts)],
        row_order=list(quantities),flow_overlay=flow_overlay,colour_limits=lims,velocity='P1 exported velocity, streamlines of in-plane projection, liquid mask T>=Tm; not 3D pathlines',
        melt_front='T=Tm (f=0.5); contrasting contour, dashed on temperature',render='tetra plane intersection, linear nodal scalar interpolation; liquid fraction evaluated on extracted vertices',
        no_panel_letters=True),fields=True,sidecars=side,vector=False)

def boundary_faces(tets):
    fs=np.concatenate([tets[:,[0,1,2]],tets[:,[0,1,3]],tets[:,[0,2,3]],tets[:,[1,2,3]]])
    _,idx,cnt=np.unique(np.sort(fs,axis=1),axis=0,return_index=True,return_counts=True)
    return fs[idx[cnt==1]]
def clip_polygon(poly,axis,value,positive=True):
    q=[]
    prev=poly[-1]
    dp=(prev[axis]-value)*(1 if positive else -1)
    for cur in poly:
        dc=(cur[axis]-value)*(1 if positive else -1)
        if (dc>=0)!=(dp>=0):
            q.append(prev+(cur-prev)*(dp/(dp-dc)))
        if dc>=0:
            q.append(cur)
        prev=cur
        dp=dc
    return np.asarray(q)
def triangulate(poly):
    return [poly[[0,j,j+1]] for j in range(1,len(poly)-1)] if len(poly)>=3 else []
def iso_triangles(F,T,U,level,axis,plane):
    ids=np.flatnonzero((F.tags==2)&(T[F.tet].min(axis=1)<level)&(T[F.tet].max(axis=1)>level))
    tris=[]
    for k in ids:
        ind=F.tet[k]
        d=T[ind]-level
        pp=[]
        for i,j in EDGES:
            if d[i]*d[j]<0:
                a=d[i]/(d[i]-d[j])
                ii,jj=ind[i],ind[j]
                pp.append(np.r_[(1-a)*F.xyz[ii]+a*F.xyz[jj],level,(1-a)*U[ii]+a*U[jj]])
        if len(pp)<3:
            continue
        p=np.array(pp)
        xyz=p[:,:3]
        center=xyz.mean(axis=0)
        _,_,v=np.linalg.svd(xyz-center,full_matrices=False)
        uv=(xyz-center)@v[:2].T
        p=p[np.argsort(np.arctan2(uv[:,1],uv[:,0]))]
        tris.extend(triangulate(clip_polygon(p,axis,plane)))
    return np.asarray(tris)
def hero(r):
    """Single editorial plate: actual cutaway and matched quantitative flow section."""
    with Fields(r) as F:
        lf=np.interp(F.t,r.h.time_s,r.h.pcm_liquid_fraction)
        candidates=np.where((lf>=.4)&(lf<=.7))[0]
        if not len(candidates):
            raise ValueError('No exported intermediate melting frame for hero')
        i=int(candidates[np.argmin(abs(lf[candidates]-.55))])
        t=float(F.t[i])
        T,U,_=F.at(t)
        s=plane_cut(F,T,U,1)
        s['melting_temperature_K']=r.c['materials']['pcm']['melting_temperature_K']
        plane=s['plane_m']
        coords=np.column_stack((F.xyz,T,U))
        def clipped(faces):
            return np.asarray([tri for face in coords[faces] for tri in triangulate(clip_polygon(face,1,plane))])
        battery=clipped(boundary_faces(F.tet[F.tags==1]))
        cap=s['points'][s['tri'][s['tags']==1]]
        battery=np.concatenate([battery,cap])
        iso=iso_triangles(F,T,U,s['melting_temperature_K'],1,plane)
        shell=clipped(boundary_faces(F.tet))
        if not len(iso):
            raise ValueError('No resolved PCM melt isosurface at selected frame')
        # Temperature norm explicitly describes the displayed battery vertices.
        bt=battery[:,:,3]-273.15
        nt=Normalize(float(bt.min()),max(float(bt.max()),float(bt.min())+1e-8))
        cmap=matplotlib.colormaps[STYLE['temperature']]
        vals=np.linalg.norm(s['points'][s['fraction']>=.5,4:7],axis=1)*1000
        vmax=max(float(vals.max()) if len(vals) else 0.,1e-12)
        nv=Normalize(0,vmax)
        fig=plt.figure(figsize=(8.0,6.15))
        # The tall physical aspect ratio is preserved; use separate axes instead of
        # squeezing the geometry between two vertical scales.
        ax=fig.add_axes([.025,.125,.51,.85],projection='3d',computed_zorder=False)
        section=fig.add_axes([.56,.125,.415,.85])
        def render(tri,color,alpha,zorder):
            if len(tri):
                obj=Poly3DCollection(tri[:,:,:3]*1000,facecolors=color,alpha=alpha,
                    edgecolors='none',antialiased=False,zorder=zorder)
                ax.add_collection3d(obj)
        # Draw the real enclosure cut perimeter as an outline, rather than
        # layering thousands of translucent triangles across the melt front.
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        lines=[]
        for face in shell:
            for a,bb in ((0,1),(1,2),(2,0)):
                if abs(face[a,1]-plane)<1e-9 and abs(face[bb,1]-plane)<1e-9:
                    lines.append(face[[a,bb],:3]*1000)
        # Outer end rims: edges shared by an end-cap face and a lateral face.
        # Use original boundary topology, then clip each edge to the retained half.
        ext=boundary_faces(F.tet)
        eclasses=defaultdict(set)
        zmin,zmax=F.xyz[:,2].min(),F.xyz[:,2].max()
        for face in ext:
            zz=F.xyz[face,2]
            typ='cap' if np.allclose(zz,zmin,atol=1e-10,rtol=0) or np.allclose(zz,zmax,atol=1e-10,rtol=0) else 'side'
            for aa,bb in ((0,1),(1,2),(2,0)):
                eclasses[tuple(sorted((int(face[aa]),int(face[bb]))))].add(typ)
        for edge,types in eclasses.items():
            if types!={'cap','side'}:
                continue
            pair=F.xyz[list(edge)].copy()
            d=pair[:,1]-plane
            if np.all(d<0):
                continue
            if d[0]*d[1]<0:
                k=int(np.argmin(d))
                j=1-k
                pair[k]=pair[k]+(pair[j]-pair[k])*(-d[k])/(d[j]-d[k])
            lines.append(pair*1000)
        if lines:
            ax.add_collection3d(Line3DCollection(lines,colors=STYLE['accent'],linewidths=.85,alpha=.75,zorder=4))
        render(iso,STYLE['colors'][1],1.,1)
        render(battery,cmap(nt(bt.mean(axis=1))),1,3)
        lo=F.xyz.min(axis=0)*1000
        hi=F.xyz.max(axis=0)*1000
        ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]))
        ax.set_box_aspect(hi-lo,zoom=1.18)
        ax.set_proj_type('ortho')
        ax.view_init(elev=31,azim=-43,roll=12)
        ax.set_axis_off()
        # The companion panel displays the native mesh section, not a fictional
        # 3D streamline rendering. Speed = magnitude of exported P1 velocity.
        cut_plot(section,s,'velocity',nv,STYLE['velocity'])
        # The battery section uses the same temperature encoding as the 3D
        # surface, with a separate colourbar from the liquid velocity.
        ps=s['points']
        tr=s['tri'][s['tags']==1]
        ij=s['ij']
        section.tripcolor(ps[:,ij[0]]*1000,ps[:,ij[1]]*1000,tr,ps[:,3]-273.15,
                          shading='gouraud',cmap=cmap,norm=nt,zorder=2)
        xi,yi,u,v=liquid_grid(s,120)
        X,Y=np.meshgrid(xi,yi)
        stream=[]
        arrows=[]
        if u.count() and float(np.ma.max(np.hypot(u,v)))>1e-10:
            st=section.streamplot(xi,yi,u,v,color=STYLE['paper'],density=1.15,
                                  linewidth=.85,arrowsize=.95,zorder=3)
            from matplotlib import patheffects
            st.lines.set_path_effects([patheffects.Stroke(linewidth=1.65,foreground=STYLE['ink'],alpha=.65),patheffects.Normal()])
            for k,seg in enumerate(st.lines.get_segments()):
                for j,(x,y) in enumerate(seg):
                    stream.append(dict(segment=k,vertex=j,x_mm=x,z_mm=y))
        else:
            issue(r.id,'No nonzero projected velocity at hero time')
        grid=pd.DataFrame(dict(x_mm=X.ravel(),z_mm=Y.ravel(),
            u_mm_s=u.filled(np.nan).ravel(),w_mm_s=v.filled(np.nan).ravel(),
            valid=(~np.ma.getmaskarray(u)).ravel()))
        cax1=fig.add_axes([.10,.055,.36,.025])
        cax2=fig.add_axes([.61,.055,.33,.025])
        fig.colorbar(ScalarMappable(norm=nt,cmap=cmap),cax=cax1,orientation='horizontal').set_label('Battery temperature [°C]')
        fig.colorbar(ScalarMappable(norm=nv,cmap=STYLE['velocity']),cax=cax2,orientation='horizontal').set_label('Exported speed [mm/s]')
        # Export every rendered surface and slice triangle, including raw vertex values.
        tabs=[]
        for typ,tr in [('battery_surface_and_cut',battery),('pcm_melt_isosurface',iso),('clipped_outer_surface',shell)]:
            q=pd.DataFrame(tr.reshape(-1,7),columns=['x_m','y_m','z_m','temperature_K','u_m_s','v_m_s','w_m_s'])
            q['surface']=typ
            q['triangle']=np.repeat(np.arange(len(tr)),3)
            q['vertex']=np.tile(np.arange(3),len(tr))
            tabs.append(q)
        pts,tri=slice_tables([s],[r],[t])
        emit(fig,'three_dimensional_battery_melting_and_convection_hero',pd.concat(tabs),[r],
            dict(time_s=t,native_liquid_fraction=float(lf[i]),selection='nearest intermediate exported frame to 55% liquid fraction',
                composition='orthographic clipped 3D geometry plus matched longitudinal velocity section',
                elevation_deg=31,azimuth_deg=-43,roll_deg=12,clip_plane_y_m=plane,
                iso_temperature_K=s['melting_temperature_K'],iso_definition='T=Tm, equivalent to liquid fraction 0.5',
                temperature_limits_C=[nt.vmin,nt.vmax],velocity_limits_mm_s=[nv.vmin,nv.vmax],
                flow='streamlines of projected P1 velocity on T>=Tm support; speed colours are full P1 vector norm; not 3D trajectories',
                temperature_surface='face average P1 nodal temperature',shell_render='actual cut perimeter and outer end-rim edges only',iso_opacity=1.0,
                phase_surface_color=STYLE['colors'][1],physical_aspect_ratio=True),fields=True,
            sidecars={'section_vertices':pts,'section_triangles':tri,'streamlines':stream,'streamline_grid':grid,'shell_cut_outline_mm':pd.DataFrame(np.asarray(lines).reshape(-1,3),columns=['x_mm','y_mm','z_mm']).assign(segment=np.repeat(np.arange(len(lines)),2))},
            vector=False)

def mesh_picture(rr):
    # One comparative mesh plate, not a gallery of CAD images.
    rr=sorted(rr,key=lambda r:r.cells)
    fig,ax=plt.subplots(1,len(rr),figsize=(2.0*len(rr),4.1),squeeze=False,layout='constrained')
    points=[]
    faces=[]
    for j,r in enumerate(rr):
        with Fields(r) as F:
            T,U,_=F.at(F.t[0])
            s=plane_cut(F,T,U)
        p=s['points']
        ij=s['ij']
        a=ax[0,j]
        a.triplot(p[:,ij[0]]*1000,p[:,ij[1]]*1000,s['tri'],color=STYLE['accent'] if 'accent' in STYLE else STYLE['secondary'],lw=.25)
        cut_axes(a,s)
        a.set_title(f'{r.cells:,} tetrahedra', fontsize=9)
        tab,tri=slice_tables([s],[r],[0.])
        tab['panel']=j
        tri['panel']=j
        points.append(tab)
        faces.append(tri)
    emit(fig,'representative_mesh_refinement_sections',pd.concat(points),rr,dict(panel_order=[r.id for r in rr],cells=[r.cells for r in rr],slice='longitudinal midpoint; lines are plane/tet intersections, not original tetra faces'),fields=True,sidecars={'triangles':pd.concat(faces)},vector=False)



def benchmark_case_path(r):
    archived=r.path/'reference_config.yaml'
    if archived.is_file():
        return archived
    path=Path(r.c['case'])
    if path.is_file():
        return path.resolve()
    raise FileNotFoundError(f'Benchmark reference case unavailable: {path}')

def exact_bench(r):
    # Independently reconstruct analytical solution using archived benchmark parameters
    # and source case properties. Benchmark-specific constants are model parameters, not results.
    refcase=benchmark_case_path(r)
    c=yaml.safe_load(refcase.read_text())
    m=c['materials']['pcm']
    rho=float(m['reference_density_kg_m3'])
    # Values are the implemented benchmark coefficients (see benchmark source).
    # Exposed via settings for reproducibility if another harness is used.
    bm=CFG['benchmark_model']
    cp=float(bm['cp_J_kgK'])
    k=float(bm['k_W_mK'])
    L=float(bm['length_m'])
    alpha=k/(rho*cp)
    T0=float(bm['stefan_initial_K'] if r.kind=='stefan' else bm['sensible_initial_K'])
    hot=T0+float(bm['hot_delta_K'])
    latent=float(m['latent_heat_J_kg'])
    lam=brentq(lambda x:math.sqrt(math.pi)*x*math.exp(x*x)*math.erf(x)-cp*(hot-T0)/latent,1e-10,2) if r.kind=='stefan' else 0
    if r.summary:
        for key,val in [('alpha_m2_s',alpha),('hot_K',hot),('initial_K',T0),('stefan_lambda',lam)]:
            if key in r.summary and not np.isclose(r.summary[key],val,rtol=1e-8,atol=1e-9):
                raise ValueError(f'Analytical parameters disagree with benchmark summary: {key}')
    rows=[]
    profiles=[]
    samples=sorted(r.path.glob('sample_*.npz'))
    for p in samples:
        with np.load(p) as a:
            t=float(a['time_s'])
            if t<=0:
                continue
            x=a['points_m'][:,0]
            T=a['temperature_K']
            frac=a['liquid_fraction']
            if not all(np.isfinite(q).all() for q in (x,T,frac)) or np.any(np.diff(x)<=0):
                raise ValueError('Invalid benchmark samples')
            row=dict(run_id=r.id,kind=r.kind,time_s=t,n=r.c['n'],spacing_m=L/r.c['n'],dt_s=r.dt,width_K=r.c['width'])
            if r.kind=='stefan':
                depth=2*lam*math.sqrt(alpha*t)
                exact=np.where(x<depth,hot-(hot-T0)*erf(x/(2*math.sqrt(alpha*t)))/erf(lam),T0)
                front=first_front(x,frac,L)
                row.update(exact_front_mm=depth*1000,computed_front_mm=front*1000,front_relative_error=(front-depth)/depth)
            else:
                n=np.arange(1,300,dtype=float)
                exact=T0+(hot-T0)*(1-x/L)-np.sum((2*(hot-T0)/(n*np.pi)*np.exp(-alpha*(n*np.pi/L)**2*t))[:,None]*np.sin(n[:,None]*np.pi*x[None,:]/L),axis=0)
            err=T-exact
            row.update(temperature_RMSE_K=np.sqrt(np.mean(err**2)),temperature_max_abs_error_K=np.max(abs(err)))
            rows.append(row)
            profiles.append(pd.DataFrame(dict(run_id=r.id,time_s=t,x_m=x,computed_K=T,analytical_K=exact,error_K=err)))
    if not rows:
        raise ValueError('No completed analytical samples')
    return pd.DataFrame(rows),pd.concat(profiles),samples+[refcase],dict(reference_case=str(refcase),alpha_m2_s=alpha,lambda_stefan=lam,T_initial_K=T0,hot_K=hot,length_m=L,source_pcm_latent_J_kg=latent)
def first_front(x,f,L):
    if f[0]<.5:
        return 0.
    q=np.flatnonzero(f<.5)
    if not len(q):
        return L
    j=q[0]
    return float(x[j-1]+(x[j]-x[j-1])*(.5-f[j-1])/(f[j]-f[j-1]))
def benchmarks(runs):
    records=[]
    prof=[]
    samples=[]
    models={}
    rr=[r for r in runs if r.kind in ('stefan','sensible') and r.complete]
    ok=[]
    for r in rr:
        try:
            a,b,p,m=exact_bench(r)
            records.append(a)
            prof.append(b)
            samples+=p
            models[r.id]=m
            ok.append(r)
        except Exception as e:
            issue(r.id,f'Analytical reanalysis failed: {e}','error')
    if not records:
        return
    a=pd.concat(records,ignore_index=True)
    b=pd.concat(prof,ignore_index=True)
    a.to_csv(OUT/'data'/'analytical_benchmark_errors.csv',index=False)
    b.to_csv(OUT/'data'/'analytical_benchmark_profiles.csv',index=False)
    dump(OUT/'data'/'analytical_benchmark_errors.meta.json',dict(models=models,sources=source_meta(ok,extra=samples),equations='Stefan: lambda sqrt(pi) exp(lambda^2) erf(lambda)=cp ΔT/L; s=2lambda sqrt(alpha t). Sensible: finite slab Dirichlet Fourier series with 299 terms. RMSE unweighted across uniformly spaced line samples.'))
    for kind in ('sensible','stefan'):
        rows=a[a.kind==kind]
        if rows.empty:
            continue
        rs=[r for r in ok if r.kind==kind]
        extra=[p for r in rs for p in r.path.glob('sample_*.npz')]+[benchmark_case_path(r) for r in rs]
        finest=max(rs,key=lambda r:r.c['n'])
        pr=b[b.run_id==finest.id]
        pr=pr[pr.time_s==pr.time_s.max()]
        fig,ax=plt.subplots(figsize=(5.4,3.2),layout='constrained')
        ax.plot(pr.x_m*1000,pr.analytical_K-273.15,'--',color=STYLE['ink'],label='Analytical')
        ax.plot(pr.x_m*1000,pr.computed_K-273.15,':',color=STYLE['colors'][0],label='Numerical')
        ax.set(xlabel='Axial position [mm]',ylabel='Temperature [°C]')
        style_axis(ax)
        legend(ax)
        if kind=='sensible':
            emit(fig,'sensible_heat_analytical_profile',pr,[finest],dict(model=models[finest.id]),extra=extra)
        else:
            plt.close(fig)
        if kind=='stefan':
            fig,ax=plt.subplots(figsize=(5.4,3.2),layout='constrained')
            fine=rows[rows.run_id==finest.id]
            ax.plot(fine.time_s/60,fine.exact_front_mm,'--',color=STYLE['ink'],label='Analytical')
            for i,r in enumerate(sorted(rs,key=lambda r:r.c['n'])):
                d=rows[rows.run_id==r.id]
                ax.plot(d.time_s/60,d.computed_front_mm,'o-',ms=3,color=STYLE['colors'][i],label=f"{1000*d.spacing_m.iloc[0]:.3f} mm")
            ax.set(xlabel='Time [min]',ylabel='Melt-front position [mm]')
            style_axis(ax)
            legend(ax)
            emit(fig,'stefan_melting_front_analytical_verification',rows,rs,dict(models=models,refinement='space, timestep and melting width co-refined; no isolated order'),extra=extra)
            final=rows.sort_values('time_s').groupby('run_id',as_index=False).tail(1).sort_values('spacing_m')
            fig,ax=plt.subplots(1,2,figsize=(6.8,3),layout='constrained')
            ax[0].loglog(final.spacing_m*1000,abs(final.front_relative_error)*100,'o-',color=STYLE['colors'][0])
            ax[1].loglog(final.spacing_m*1000,final.temperature_RMSE_K,'s-',color=STYLE['colors'][1])
            ax[0].set(xlabel='Axial spacing [mm]',ylabel='Final front error [%]')
            ax[1].set(xlabel='Axial spacing [mm]',ylabel='Final temperature RMSE [K]')
            for q in ax:
                style_axis(q)
            emit(fig,'stefan_combined_refinement_errors',final,rs,dict(refinement='co-refinement; not observed spatial order'),extra=extra)
def faden(runs):
    refpath=ARGS.experimental_data
    rr=[r for r in runs if r.kind=='faden']
    if not rr:
        return
    if not refpath.exists():
        issue('Faden','Experimental reference NPZ unavailable; comparison omitted','error')
        return
    allrows=[]
    # Failed runs explicitly remain separate, no successful-validation claim.
    with np.load(refpath) as ref:
        expkeys=sorted({k[:-4] for k in ref.files if k.endswith('pb_x')})
        for r in rr:
            try:
                rows=[]
                profiles=[]
                piv=[]
                samples=sorted(r.path.glob('sample_*.npz'))
                for p in samples:
                    with np.load(p) as a:
                        t=float(a['time_s'])
                        minute=int(round(t/60))
                        if t<=0:
                            continue
                        pts=a['points_m']
                        x=np.unique(pts[:,0])
                        y=np.unique(pts[:,1])
                        f=a['liquid_fraction'].reshape(len(y),len(x))
                        U=a['velocity_m_s'].reshape(len(y),len(x),3)
                        if not np.allclose(pts[:,:2],np.array([(xx,yy) for yy in y for xx in x])):
                            raise ValueError('Unexpected sample point ordering')
                        L=CFG['benchmark_model']['length_m']
                        front=np.array([first_front(x,ff,L) for ff in f])
                        profiles.append(pd.DataFrame(dict(run_id=r.id,time_s=t,series='Simulation',y_mm=y*1000,x_front_mm=front*1000)))
                        for pre in expkeys:
                            if int(pre.split('_')[1])!=minute:
                                continue
                            e=pre.split('_')[0]
                            ex=ref[pre+'pb_x'].ravel()/1000
                            ey=ref[pre+'pb_y'].ravel()/1000
                            ok=np.isfinite(ex)&np.isfinite(ey)
                            ex=ex[ok]
                            ey=ey[ok]
                            ey,inv=np.unique(ey,return_inverse=True)
                            ex=np.bincount(inv,weights=ex)/np.bincount(inv)
                            # Evaluate area for both on the same experimental / numerical overlap,
                            # and preserve per-experiment values (no pixel pseudo-replication).
                            yl=max(y[0],ey[0])
                            yh=min(y[-1],ey[-1])
                            if yh<=yl:
                                continue
                            common=np.unique(np.r_[yl,ey[(ey>yl)&(ey<yh)],y[(y>yl)&(y<yh)],yh])
                            sim=np.interp(common,y,front)
                            meas=np.interp(common,ey,ex)
                            delta=np.interp(ey[(ey>=yl)&(ey<=yh)],y,front)-ex[(ey>=yl)&(ey<=yh)]
                            trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
                            row=dict(run_id=r.id,complete=r.complete,time_s=t,experiment=e,front_rmse_mm=np.sqrt(np.mean(delta**2))*1000,
                                     front_bias_mm=np.mean(delta)*1000,simulation_area_fraction=trap(sim,common)/(L*(yh-yl)),measurement_area_fraction=trap(meas,common)/(L*(yh-yl)))
                            profiles.append(pd.DataFrame(dict(run_id=r.id,time_s=t,series=e,y_mm=ey*1000,x_front_mm=ex*1000)))
                            if pre+'u' in ref:
                                px=ref[pre+'x'].ravel()/1000
                                py=ref[pre+'y'].ravel()/1000
                                u=ref[pre+'u'].ravel()
                                v=ref[pre+'v'].ravel()
                                ok=np.isfinite(px)&np.isfinite(py)&np.isfinite(u)&np.isfinite(v)&((u!=0)|(v!=0))&(px>=x[0])&(px<=x[-1])&(py>=yl)&(py<=yh)&(px<=np.interp(py,ey,ex))
                                px,py,u,v=px[ok],py[ok],u[ok],v[ok]
                                xy=np.c_[py,px]
                                good=RegularGridInterpolator((y,x),f)(xy)>=.9
                                row.update(piv_eligible=len(u),piv_common=int(good.sum()),piv_coverage=float(good.mean()) if len(good) else np.nan)
                                if good.any():
                                    up=1000*RegularGridInterpolator((y,x),U[:,:,0])(xy[good])
                                    vp=1000*RegularGridInterpolator((y,x),U[:,:,1])(xy[good])
                                    row.update(piv_vector_rmse_mm_s=np.sqrt(np.mean((up-u[good])**2+(vp-v[good])**2)),
                                               piv_measured_speed_mm_s=np.mean(np.hypot(u[good],v[good])),piv_predicted_speed_mm_s=np.mean(np.hypot(up,vp)))
                                    piv.append(pd.DataFrame(dict(time_s=t,experiment=e,x_mm=px[good]*1000,y_mm=py[good]*1000,u_measured_mm_s=u[good],v_measured_mm_s=v[good],u_predicted_mm_s=up,v_predicted_mm_s=vp)))
                            rows.append(row)
                if not rows:
                    raise ValueError('No matching experiment snapshots')
                d=pd.DataFrame(rows)
                p=pd.concat(profiles)
                allrows.append(d)
                stem=OUT/'audit'/f'experimental_comparison_{slug(r.id)}'
                d.to_csv(stem.with_suffix('.csv'),index=False)
                p.to_csv(stem.with_name(stem.name+'_front_profiles.csv'),index=False)
                if piv:
                    pd.concat(piv).to_csv(stem.with_name(stem.name+'_piv_vectors.csv'),index=False)
                dump(stem.with_suffix('.meta.json'),dict(status='comparison only; not evidence of validation success',
                    complete=r.complete,sources=source_meta([r],extra=[refpath,*samples]),
                    equations='common-height overlap for front area; RMSE per experiment; PIV common liquid support f>=0.9'))
            except Exception as e:
                issue(r.id,f'Experimental comparison failed: {e}\n{traceback.format_exc()}','error')
    if allrows:
        pd.concat(allrows).to_csv(OUT/'audit'/'experimental_comparisons_including_failed_runs.csv',index=False)

def supplementary_temporal(runs,reference_duration):
    # Prefix studies: find full-duration matching physics/mesh at other dt, compare only shared time.
    for r in runs:
        if r.kind!='battery' or not r.complete or r.duration>=reference_duration:
            continue
        rr=[s for s in runs if s.kind=='battery' and s.complete and s.duration>=r.duration and s.meshhash==r.meshhash and not compare_physics(r.c,s.c) and s.dt!=r.dt]
        if not rr:
            issue(r.id,'No full-duration comparator for prefix study')
            continue
        rr=sorted(rr,key=lambda s:abs(s.dt-r.dt))
        s=rr[0]
        t=np.unique(np.r_[r.h.time_s,s.h.time_s])
        t=t[t<=r.duration]
        tab=pd.DataFrame(dict(time_s=t,refined_Tmax_K=np.interp(t,r.h.time_s,r.h.battery_Tmax_K),comparison_Tmax_K=np.interp(t,s.h.time_s,s.h.battery_Tmax_K),
            refined_LF=np.interp(t,r.h.time_s,r.h.pcm_liquid_fraction),comparison_LF=np.interp(t,s.h.time_s,s.h.pcm_liquid_fraction)))
        fig,ax=plt.subplots(2,1,figsize=(5.5,4),layout='constrained',sharex=True)
        for x in (r,s):
            d=x.h[x.h.time_s<=r.duration]
            ax[0].plot(d.time_s/60,d.battery_Tmax_K-273.15,label=f'{x.dt:g} s')
            ax[1].plot(d.time_s/60,d.velocity_nodal_max_m_s*1000,label=f'{x.dt:g} s')
        ax[0].set_ylabel('Maximum temperature [°C]')
        ax[1].set_ylabel('Native peak speed [mm/s]')
        ax[1].set_xlabel('Time [min]')
        for a in ax:
            style_axis(a)
            legend(a)
        native=pd.concat([x.h[x.h.time_s<=r.duration][['time_s','battery_Tmax_K','velocity_nodal_max_m_s','pcm_liquid_fraction']].assign(run_id=x.id) for x in (r,s)])
        emit(fig,f'targeted_temporal_prefix_{slug(r.id)}',native,[r,s],dict(common_duration_s=r.duration,max_T_difference_K=np.max(abs(tab.refined_Tmax_K-tab.comparison_Tmax_K)),max_LF_difference_pp=100*np.max(abs(tab.refined_LF-tab.comparison_LF))),sidecars={'matched_comparison':tab})



def compose_figures():
    """Assemble the principal figures without altering plotted field values."""
    import shutil
    source=OUT/'components'
    output=OUT/'figures'
    output.mkdir(exist_ok=True)
    def save(name, panels, layout):
        files=[source/(panel[0]+'.png') for panel in panels]
        if not all(p.is_file() for p in files):
            return  # A partial study may not contain every comparison.
        if len(panels)==1:
            shutil.copyfile(files[0],output/(name+'.png'))
        else:
            if layout=='mechanisms':
                fig=plt.figure(figsize=(10,6.6),layout='constrained')
                gs=fig.add_gridspec(2,2,width_ratios=[.9,1.1])
                axes=[fig.add_subplot(gs[:,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[1,1])]
            else:
                fig,axes=plt.subplots(1,len(panels),figsize=(11,4.2),layout='constrained',
                                      gridspec_kw={'width_ratios': [1,1.15]})
            for ax,file,(_,title) in zip(axes,files,panels):
                ax.imshow(plt.imread(file))
                ax.set_title(title, fontsize=11, loc='left')
                ax.axis('off')
            fig.savefig(output/(name+'.png'),dpi=STYLE['dpi'],bbox_inches='tight',pad_inches=.08)
            plt.close(fig)
        dump(output/(name+'.meta.json'),dict(components=[dict(file=str(file.relative_to(OUT)),sha256=digest(file),title=title)
            for file,(_,title) in zip(files,panels)],output_sha256=digest(output/(name+'.png'))))
    save('battery_melting_and_convection',[('three_dimensional_battery_melting_and_convection_hero','')],None)
    save('melting_progression',[('melting_progression_temperature_and_front','')],None)
    save('transport_mechanisms', [('natural_convection_mechanism_fields','Temperature and melt interface'),
         ('flow_battery_temperature_histories','Natural convection'),('latent_battery_temperature_histories','Latent heat')],'mechanisms')
    save('material_performance',[('pcm_material_final_temperature','')],None)
    save('thermal_design_tradeoffs',[('pcm_thickness_temperature_mass_tradeoff','PCM thickness and mass'),
         ('finite_duration_operating_load_envelope','One-hour operating envelope')],None)
    save('analytical_verification',[('representative_mesh_refinement_sections','Battery mesh sections'),
         ('stefan_combined_refinement_errors','Stefan benchmark errors')],None)


def main():
    global ARGS, OUT, STYLE, CFG, BASE
    root=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--results', type=Path, default=root/'runs')
    ap.add_argument('--output', type=Path, default=root/'analysis')
    ap.add_argument('--settings', type=Path, default=root/'postprocessing.yaml')
    ap.add_argument('--experimental-data', type=Path, default=root/'data/experimental_reference.npz')
    ap.add_argument('--no-fields', action='store_true', help='Analyse histories without XDMF/HDF5 fields')
    ap.add_argument('--min-available-mib', type=int, default=1800, help='Linux memory gate; zero disables it')
    ap.add_argument('--quadrature', type=int, default=6)
    ap.add_argument('--all-field-frames', action='store_true', help='Integrate all frames rather than first/middle/last')
    ARGS=ap.parse_args()
    if not ARGS.results.is_dir():
        ap.error('Results directory does not exist')
    if not 3<=ARGS.quadrature<=12:
        ap.error('Quadrature must be 3–12')
    OUT=ARGS.output.resolve()
    if OUT.exists() and any(OUT.iterdir()):
        ap.error('Choose a new empty analysis directory')
    for folder in ('figures','components','data','audit'):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    CFG=yaml.safe_load(ARGS.settings.read_text())
    STYLE={**DEFAULT_STYLE,**CFG['style']}
    apply_style()
    runs, rr=discover(ARGS.results.resolve())
    for r in runs:
        if r.kind!='battery':
            continue
        try:
            DATA[r.id], ROWS[r.id]=analyse(r)
        except Exception as exc:
            issue(r.id,f'History analysis failed: {exc}','error')
    rr=[r for r in rr if r.id in ROWS]
    if rr:
        BASE, family=choose_reference(rr)
        groups=groups_for(BASE,rr)
        metrics=pd.DataFrame([ROWS[r.id] for r in rr])
        metrics['dataset_class']=np.where(metrics.duration_s==BASE.duration,'primary_full_duration','supplementary_prefix')
        metrics.to_csv(OUT/'data'/'simulation_summary.csv',index=False)
        histories=pd.concat([DATA[r.id] for r in rr],ignore_index=True)
        histories['dataset_class']=histories.run_id.map(metrics.set_index('run_id').dataset_class)
        histories.to_csv(OUT/'data'/'thermal_histories.csv',index=False)
        dump(OUT/'data'/'simulation_summary.meta.json',dict(sources=source_meta(rr),
            equations='Exact prescribed heat integral; backward-Euler exterior flux; latent = rho V L (f-f0); first crossing linearly interpolated.'))
        for key in ('load','flow','latent'):
            if key in groups:
                safe(key,history_plot,groups[key],key,'battery_Tmax_C','Maximum battery temperature [°C]',f'{key}_battery_temperature_histories',True)
        if 'material' in groups:
            safe('materials',metric_bars,groups['material'],'material','final_Tmax_C','Final maximum temperature [°C]','pcm_material_final_temperature')
        safe('energy',energy_plot,BASE)
        safe('design',design_plots,groups)
        safe('refinement',refinement,family)
        safe('prefix studies',supplementary_temporal,rr,BASE.duration)
        if not ARGS.no_fields:
            candidates=[r for r in family if r.cells>BASE.cells and any(s.meshhash==r.meshhash and s.dt>r.dt for s in family)]
            hero_base=max(candidates or family,key=lambda r:(r.cells,-r.dt))
            safe('hero',hero,hero_base)
            tt=safe('progression selection',frame_select,hero_base)
            if tt:
                safe('melting fields',slices_figure,[hero_base]*len(tt),tt,'melting_progression_temperature_and_front',('temperature',))
            if 'flow' in groups:
                pair=groups['flow']
                on=next(r for r in pair if r.c['physics']['flow_enabled'])
                tt=safe('convection selection',frame_select,on)
                if tt:
                    safe('convection fields',slices_figure,pair,[tt[len(tt)//2]]*len(pair),'natural_convection_mechanism_fields',('temperature',),flow_overlay=True)
            sg=defaultdict(list)
            for r in family:
                sg[r.dt].append(r)
            best=max(sg.values(),key=lambda x:len({r.cells for r in x}))
            safe('mesh',mesh_picture,list({r.cells:r for r in best}.values()))
            records=[]
            for r in rr:
                a=safe('field integration '+r.id,audit_fields,r)
                if a:
                    records+=a
            pd.DataFrame(records).to_csv(OUT/'audit'/'independent_field_integrals.csv',index=False)
            dump(OUT/'audit'/'independent_field_integrals.meta.json',dict(sources=source_meta(rr,True),
                method='Duffy-mapped Gauss tetrahedral quadrature of P1 temperature and constitutive law; exported P1 velocity',quadrature_order=ARGS.quadrature))
    safe('analytical verification',benchmarks,runs)
    safe('experimental comparison',faden,runs)
    dump(OUT/'audit'/'run_inventory.json',[dict(run_id=r.id,kind=r.kind,complete=r.complete,final_time_s=r.end,target_time_s=r.duration,inputs=source_meta([r])) for r in runs])
    safe('principal figures',compose_figures)
    dump(OUT/'audit'/'issues.json',ISSUES)
    dump(OUT/'figure_manifest.json',dict(figures=MANIFEST,settings_sha256=digest(ARGS.settings),script_sha256=digest(Path(__file__))))
    print(f'Finished: {len(MANIFEST)} figures; inspect audit/issues.json',flush=True)
    return int(not runs or any(x['severity']=='error' for x in ISSUES))

if __name__=='__main__':
    raise SystemExit(main())
