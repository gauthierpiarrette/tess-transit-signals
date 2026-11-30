"""Independent implementation of fixed-ephemeris aperture-depth checks.

Reads the archived extracted photometry; performs no search in period or epoch.
White-noise errors use full OLS covariance and propagation through depth/baseline.
Time-based Bartlett sandwich errors at fixed 20/40/60 minute scales are sensitivity
checks, not a calibrated false-alarm probability. Controls overlap and are not
independent trials. The original pipeline error is retained for comparison.
"""
from pathlib import Path
import argparse
import json
import numpy as np

P, T0, DUR = 11.4674163, 3199.03883, 0.09625043
OLD, NEW = [2, 29, 69, 96, 105], [106, 107]

def event(t, y, center, duration=DUR):
    dt = (t - center) / duration
    inn = np.abs(dt) < 0.35
    out = (np.abs(dt) > 1) & (np.abs(dt) < 3.5)
    coverage = dict(n_in=int(inn.sum()), n_pre=int((out & (dt < 0)).sum()), n_post=int((out & (dt > 0)).sum()))
    if coverage['n_in'] < 2 or coverage['n_pre'] < 3 or coverage['n_post'] < 3:
        return dict(used=False, **coverage)
    sel = inn | out
    order = np.argsort(t[sel])
    tt, x, yy, is_in = t[sel][order], dt[sel][order], y[sel][order], inn[sel][order]
    design = np.column_stack((np.ones(len(x)), x, -is_in.astype(float)))
    inv = np.linalg.inv(design.T @ design)
    coeff = np.linalg.lstsq(design, yy, rcond=None)[0]
    residual = yy - design @ coeff
    if coeff[0] <= 0:
        return dict(used=False, **coverage)
    variance = residual @ residual / (len(x) - 3)
    gradient = np.array([-coeff[2] / coeff[0]**2, 0., 1. / coeff[0]])
    white = np.sqrt(max(gradient @ (variance * inv) @ gradient, 0))
    original = np.sqrt(variance * (1/inn.sum() + 1/out.sum())) / coeff[0]
    # Influence weights give the full fitted-depth sandwich variance. Pairwise
    # lag weights use actual elapsed time, so missing cadences are not joined.
    influence = (design @ inv @ gradient) * residual
    gaps = np.abs(tt[:, None] - tt[None, :]) * 1440
    errors = {}
    for minutes in (20, 40, 60):
        kernel = np.maximum(0., 1 - gaps / minutes)
        v = influence @ kernel @ influence * len(x) / (len(x) - 3)
        errors[str(minutes)] = float(np.sqrt(max(v, 0)) * 1e6)
    return dict(used=True, **coverage, depth_ppm=float(coeff[2]/coeff[0]*1e6),
                original_err_ppm=float(original*1e6), ols_err_ppm=float(white*1e6),
                sandwich_err_ppm=errors, baseline=float(coeff[0]), slope=float(coeff[1]),
                residual_rms=float(np.sqrt(variance)), rows=int(sel.sum()))

def events(data, sectors, shift=0., column='flux_r1p8', duration=DUR, period=P, t0=T0):
    rows=[]
    for sector in sectors:
        d=data[sector]; t=d['btjd']; y=d[column]
        for epoch in range(int(np.ceil((t.min()-t0-shift)/period)),int(np.floor((t.max()-t0-shift)/period))+1):
            tc=t0+shift+epoch*period
            rows.append(dict(sector=sector, epoch=epoch, predicted_btjd=tc, **event(t,y,tc,duration)))
    return rows

def combine(rows, kind='ols'):
    used=[r for r in rows if r['used']]
    if not used: return None
    if kind.startswith('hac'):
        errs=np.array([max(r['ols_err_ppm'],r['sandwich_err_ppm'][kind[3:]]) for r in used])
    else: errs=np.array([r[kind+'_err_ppm'] for r in used])
    weights=errs**-2
    depth=np.dot(weights,[r['depth_ppm'] for r in used])/weights.sum()
    error=weights.sum()**-.5
    return dict(n=len(used),depth_ppm=float(depth),error_ppm=float(error),depth_over_error=float(depth/error))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--out',type=Path,default=Path('reproduced_new_sectors'))
    args=ap.parse_args()
    base=args.base
    data={s:np.genfromtxt(base/f'data/TIC116156680_s{s:03d}_aperture.csv',delimiter=',',names=True) for s in OLD+NEW}
    old, new=events(data,OLD),events(data,NEW)
    out=dict(ephemeris=dict(period_days=P,epoch_btjd=T0,duration_days=DUR),old_events=old,new_events=new)
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code/src'))
    from newstars.pixels import odd_even
    historical=events(data,OLD,period=11.467364360622199,t0=3199.037526860517)
    rows=np.array([[r['sector'],r['epoch'],r['depth_ppm']/1e6,r['original_err_ppm']/1e6] for r in historical if r['used']])
    oe=odd_even(rows)
    out['published_odd_even_reproduced']={key:oe[key] for key in ['odd_ppm','odd_err_ppm','even_ppm','even_err_ppm','n_odd','n_even']}
    out['combined']={label:{kind:combine(rows,kind) for kind in ('original','ols','hac20','hac40','hac60')} for label,rows in [('old',old),('new',new)]}
    controls=[]
    for sh in np.arange(5*DUR,P-5*DUR,DUR):
        rows=events(data,NEW,float(sh))
        controls.append(dict(shift_days=float(sh),**{kind:combine(rows,kind) for kind in ('original','ols','hac20','hac40','hac60')}))
    out['controls']=controls
    old_controls=[]
    for sh in np.arange(5*DUR,P-5*DUR,DUR):
        old_controls.append(dict(shift_days=float(sh),original=combine(events(data,OLD,float(sh)),'original')))
    old_values=np.array([r['original']['depth_ppm'] for r in old_controls if r['original']])
    out['old_controls']=old_controls
    out['old_control_scatter_ppm']=float(1.4826*np.median(np.abs(old_values-np.median(old_values))))
    out['control_summary']={}
    for kind in ('original','ols','hac20','hac40','hac60'):
        vals=np.array([r[kind]['depth_ppm'] for r in controls if r[kind]])
        z=np.array([r[kind]['depth_over_error'] for r in controls if r[kind]])
        obs=out['combined']['new'][kind]
        out['control_summary'][kind]=dict(n=len(vals),mean_ppm=float(vals.mean()),median_ppm=float(np.median(vals)),
            robust_scatter_ppm=float(1.4826*np.median(np.abs(vals-np.median(vals)))),std_ppm=float(vals.std(ddof=1)),
            min_ppm=float(vals.min()),max_ppm=float(vals.max()),max_depth_over_error=float(z.max()),
            depth_exceedances=int((vals>=obs['depth_ppm']).sum()),studentized_exceedances=int((z>=obs['depth_over_error']).sum()))
    out['sensitivity']={}
    for col in ('flux_r1p5','flux_r1p8','flux_r2p2'):
        out['sensitivity'][col]={label:combine(events(data,sectors,column=col),'hac60') for label,sectors in [('old',OLD),('new',NEW)]}
    out['per_sector']={str(s):{kind:combine([r for r in new if r['sector']==s],kind) for kind in ('ols','hac60')} for s in NEW}
    out['leave_one_out']={str(r['epoch']):combine([q for q in new if q['epoch']!=r['epoch']],'hac60') for r in new if r['used']}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'analysis.json').write_text(json.dumps(out,indent=2)+'\n')
    make_figure(data,old,new,out,args.out)
    print(json.dumps({k:v for k,v in out.items() if k not in ('old_events','controls','old_controls')},indent=2))

def make_figure(data,old,new,result,out):
    """Use the same per-event linear baselines as the numerical measurement."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True)
    for ax,rows,title in zip(axes,[old,new],['Original sectors (10 usable events)','Sectors 106 and 107 (3 usable events)']):
        hours,values,weights=[],[],[]
        for r in rows:
            if not r['used']: continue
            d=data[r['sector']]; dt=(d['btjd']-r['predicted_btjd'])/DUR
            sel=np.abs(dt)<3.5
            rel=(d['flux_r1p8'][sel]-r['baseline']-r['slope']*dt[sel])/r['baseline']*1e6
            hours.extend(dt[sel]*DUR*24); values.extend(rel)
            weights.extend(np.full(sel.sum(),(r['residual_rms']/r['baseline']*1e6)**-2))
        hours,values,weights=map(np.asarray,(hours,values,weights))
        ax.scatter(hours,values,s=3,color='0.8',rasterized=True)
        edges=np.arange(-8.5,8.51,0.5)
        x,y,e=[],[],[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            m=(hours>=lo)&(hours<hi)
            if m.sum()<3: continue
            x.append((lo+hi)/2); y.append(float(np.average(values[m],weights=weights[m]))); e.append(float(weights[m].sum()**-.5))
        ax.errorbar(x,y,yerr=e,fmt='o',color='#234f70',ms=3.5,elinewidth=.8)
        ax.axvspan(-.35*DUR*24,.35*DUR*24,color='#ecc9c9',alpha=.5,lw=0)
        ax.axhline(0,color='.4',lw=.7)
        ax.axhline(-result['combined']['old']['original']['depth_ppm'],color='#a33b3b',ls='--',lw=1)
        ax.set(xlim=(-8.3,8.3),ylim=(-11000,11000),title=title,xlabel='Hours from published mid-transit')
    axes[0].set_ylabel('Flux minus fitted local baseline (ppm)')
    fig.tight_layout()
    fig.savefig(out/'new_sectors.pdf')
    fig.savefig(out/'new_sectors.png',dpi=160)

if __name__=='__main__': main()
