"""Run the serial-link lab and produce plots and machine-readable measurements."""
import argparse
import csv
from dataclasses import asdict, replace
import json
from pathlib import Path
import platform
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.signal import lfilter
from link_model import Config, Receiver, TAP_UI, run_case

BLUE, GREEN, MUTED, GRID = '#214eb4', '#008477', '#42546d', '#d8e2ef'
plt.rcParams.update({'font.family':'DejaVu Sans','figure.facecolor':'#f4f7fc','axes.facecolor':'white',
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a6b5c9','axes.labelcolor':'#172b46',
    'xtick.color':MUTED,'ytick.color':MUTED,'grid.color':GRID,'grid.alpha':.8,
    'axes.titleweight':'bold','axes.titlesize':12,'axes.grid':True,'axes.axisbelow':True,'savefig.dpi':170,
    'legend.framealpha':.9})

def csv_out(path, rows):
    with path.open('w', newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def eye_trace(c, rx, rng, count=460):
    cfg=c.cfg
    x=np.linspace(-1,1,161)
    slots=rng.integers(127,size=count)
    j=rng.normal(0.,cfg.jitter_ps/cfg.ui_ps,(count,1,3))
    t=slots[:,None,None]+rx.phase_ui+x[None,:,None]+TAP_UI+j
    # Correlated along the drawn time axis for readability, independent between tap inputs.
    eps=rng.normal(0.,cfg.noise_v,(count,len(x),3))
    rho=.86
    z=lfilter([np.sqrt(1-rho**2)],[1,-rho],eps,axis=1,
              zi=rng.normal(0.,rho*cfg.noise_v,(count,1,3)))[0]
    y=rx.apply(c.sample(t)+z)
    return x*cfg.ui_ps,y

def fmt_ber(value):
    return f'{value:.2e}'

def title(fig, text, sub):
    fig.text(.07,.965,text,ha='left',va='top',fontsize=17,fontweight='bold',color='#102844')
    fig.text(.07,.915,sub,ha='left',va='top',fontsize=9.5,color=MUTED)

def eyes_plot(c,branches,out):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.8),sharey=True)
    rng=np.random.default_rng(np.random.SeedSequence([c.cfg.seed,3]))
    trace=[]
    for d in branches:
        rx=Receiver(d['phase_ui'],d['taps'],d['offset_v'])
        trace.append(eye_trace(c,rx,rng))
    lim=max(float(np.percentile(np.abs(a),99.98)) for _,a in trace)+.04
    for ax,d,(x,y),col,name in zip(axes,branches,trace,[BLUE,GREEN],['Unequalized','3-tap FFE']):
        ax.plot(x,y.T,alpha=.055,color=col,linewidth=.76)
        ax.axhline(0,c=MUTED,linestyle=':',linewidth=1)
        ax.axvline(0,c=MUTED,linestyle='--',linewidth=1)
        ax.set(title=f'{name}  |  {d["height_pct"]:.1f}% height, {d["width_ps"]:.1f} ps width',
               xlabel='Time from decision phase (ps)', xlim=(x[0],x[-1]),ylim=(-lim,lim))
    axes[0].set_ylabel('Signal (V; 1 V nominal TX swing)')
    title(fig,'10 Gbps NRZ link: before and after equalization' if c.cfg.rate_gbps==10 else f'{c.cfg.rate_gbps:g} Gbps NRZ link: before and after FFE',
          f'PRBS7  /  {c.cfg.cutoff_ghz:g} GHz channel  /  {c.cfg.jitter_ps:g} ps RMS jitter  /  {1e3*c.cfg.noise_v:g} mV RMS RX noise')
    fig.subplots_adjust(left=.08,right=.97,top=.82,bottom=.14,wspace=.20)
    fig.savefig(out/'eye_comparison.png');plt.close(fig)

def diagnostics_plot(c,branches,out):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.65))
    for d,col,lab in zip(branches,[BLUE,GREEN],['Unequalized','3-tap FFE']):
        axes[0].semilogy(d['phase_ps'],np.clip(d['estimated_profile'],1e-14,None),color=col,lw=2,label=lab)
        axes[0].scatter(0,max(1e-14,d['estimated_ber']),color=col,s=23,zorder=3)
    axes[0].set(xlabel='Decision phase offset (ps)',ylabel='Estimated BER',title='BER bathtub (fixed taps)')
    axes[0].legend(fontsize=8)
    cmax=min(c.fs_ghz*.49,max(c.cfg.rate_gbps*.8,c.cfg.cutoff_ghz*1.08))
    freq=np.linspace(0,cmax,350)
    axes[1].plot(freq,c.gain_db(freq),color=BLUE,lw=2)
    axes[1].axvline(c.cfg.cutoff_ghz,ls='--',c=GREEN,lw=1,label='−3 dB bandwidth')
    axes[1].axvline(c.cfg.rate_gbps/2,ls=':',c=MUTED,lw=1,label='NRZ Nyquist')
    axes[1].set(xlabel='Frequency (GHz)',ylabel='Voltage gain (dB)',title='Modeled lossy channel')
    axes[1].legend(fontsize=8)
    title(fig,'Receiver timing and channel response','BER curves are model estimates; values below 1e−14 are clipped for plotting.')
    fig.subplots_adjust(left=.09,right=.98,top=.80,bottom=.16,wspace=.34)
    fig.savefig(out/'timing_and_channel.png');plt.close(fig)

def sweep_plot(rows,xkey,xlabel,filename,out):
    fig,axes=plt.subplots(1,2,figsize=(11.4,4.65))
    for prefix,col,label in [('raw',BLUE,'Unequalized'),('ffe',GREEN,'3-tap FFE')]:
        x=[r[xkey] for r in rows]
        axes[0].semilogy(x,np.clip([r[prefix+'_estimated_ber'] for r in rows],1e-14,None),
                         '-o',c=col,lw=2,ms=4,label=label)
        axes[1].plot(x,[r[prefix+'_eye_width_ps'] for r in rows],'-o',c=col,lw=2,ms=4,label=label)
    axes[0].set(xlabel=xlabel,ylabel='Estimated BER',title='Bit error rate')
    axes[1].set(xlabel=xlabel,ylabel='Eye width (ps)',title='Decision aperture')
    for ax in axes: ax.legend(fontsize=8)
    title(fig,'Sensitivity to '+('channel bandwidth' if xkey=='cutoff_ghz' else 'receiver jitter'),
          'Each operating point uses independent calibration. Exact counted BER and eye height are in the CSV.')
    fig.subplots_adjust(left=.09,right=.98,top=.80,bottom=.16,wspace=.30)
    fig.savefig(out/filename);plt.close(fig)

def simple(d):
    skip={'phase_ps','estimated_profile'}
    return {k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in d.items() if k not in skip}

def sweep(base,values,key,out,filename,summary,nominal, sweep_bits):
    field={'cutoff_ghz':'cutoff_ghz','jitter_ps':'jitter_ps'}[key]
    rows=[]
    for val in sorted(set(values)):
        cfg=replace(base,**{field:val,'bits':sweep_bits})
        if val==getattr(base,field) and cfg.bits==base.bits:
            branches,jit=nominal
        else:
            _,branches,jit=run_case(cfg,profile_grid=41)
        r={key:val,'test_bits':cfg.bits,'sampled_jitter_rms_ps':jit}
        for a in branches:
            name=a['label']
            r.update({name+'_eye_height_pct':a['height_pct'],name+'_eye_width_ps':a['width_ps'],
                      name+'_bit_errors':a['bit_errors'],name+'_counted_ber':a['counted_ber'],
                      name+'_estimated_ber':a['estimated_ber'],name+'_phase_ui':a['phase_ui']})
        rows.append(r)
    csv_out(out/(filename+'.csv'),rows)
    sweep_plot(rows,key,summary,filename+'.png',out)
    return rows

def values(s):
    try:
        seq=[float(q.strip()) for q in s.split(',')]
        if not seq or not all(np.isfinite(seq)): raise ValueError
        return seq
    except ValueError as e:
        raise argparse.ArgumentTypeError("Expected comma-separated finite numbers.") from e

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--rate-gbps',type=float,default=10.)
    p.add_argument('--cutoff-ghz',type=float,default=2.5)
    p.add_argument('--order',type=int,default=3)
    p.add_argument('--jitter-ps',type=float,default=1.)
    p.add_argument('--noise-v',type=float,default=.040)
    p.add_argument('--samples-per-ui',type=int,default=64)
    p.add_argument('--bits',type=int,default=500_000)
    p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--tail-pct',type=float,default=1.,help='Eye percentile on each rail, e.g. 1 for 1st/99th.')
    p.add_argument('--bandwidth-sweep',type=values,help='Comma-separated cutoffs (GHz).')
    p.add_argument('--jitter-sweep',type=values,help='Comma-separated RMS jitter values (ps).')
    p.add_argument('--sweep-bits',type=int,default=127_000)
    p.add_argument('--no-sweep',action='store_true',help='Skip bandwidth and jitter sweeps.')
    args=p.parse_args(argv)
    cfg=Config(**{k:getattr(args,k) for k in Config.__dataclass_fields__})
    bw=args.bandwidth_sweep or [cfg.rate_gbps*x for x in (.175,.20,.25,.30,.35,.50,.75)]
    jt=args.jitter_sweep or [cfg.ui_ps*x for x in (0,.005,.01,.02,.04)]
    try:
        cfg.validate()
        if not args.no_sweep:
            for x in bw: replace(cfg,cutoff_ghz=x,bits=args.sweep_bits).validate()
            for x in jt: replace(cfg,jitter_ps=x,bits=args.sweep_bits).validate()
    except ValueError as e:
        p.error(str(e))
    args.output.mkdir(parents=True,exist_ok=True)
    c, d, jit=run_case(cfg)
    eyes_plot(c,d,args.output)
    diagnostics_plot(c,d,args.output)
    csv_out(args.output/'phase_profile.csv',[
        {'phase_offset_ps':x,'raw_estimated_ber':a,'ffe_estimated_ber':b}
        for x,a,b in zip(d[0]['phase_ps'],d[0]['estimated_profile'],d[1]['estimated_profile'])
    ])
    report={'configuration':asdict(cfg),'ui_ps':cfg.ui_ps,'channel_gain_at_nyquist_db':float(c.gain_db(cfg.rate_gbps/2)[0]),
            'sampled_jitter_rms_ps':jit,'receivers':[simple(x) for x in d],
            'tool_versions':{'python':platform.python_version(),'numpy':np.__version__,'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}}
    if not args.no_sweep:
        report['bandwidth_sweep']=sweep(cfg,bw,'cutoff_ghz',args.output,'bandwidth_sweep','−3 dB channel cutoff (GHz)',(d,jit),args.sweep_bits)
        report['jitter_sweep']=sweep(cfg,jt,'jitter_ps',args.output,'jitter_sweep','RMS timing jitter (ps)',(d,jit),args.sweep_bits)
    (args.output/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=[f'Serial Link Lab | {cfg.rate_gbps:g} Gbps NRZ PRBS7, {cfg.ui_ps:g} ps/UI',
           f'{cfg.cutoff_ghz:g} GHz cutoff; {cfg.order}-pole Butterworth; {cfg.jitter_ps:g} ps RMS jitter; {cfg.noise_v*1e3:g} mV RMS receiver noise.',
           f'Eye definition: {cfg.tail_pct:g}th/{100-cfg.tail_pct:g}th percentile; normalized to 1 V transmitted swing.',
           f'Observed standard deviation of injected timing jitter: {jit:.4f} ps.',
           '', '| Receiver | Eye height | Eye width | Counted BER (errors/test bits) | Estimated BER |',
           '|---|---:|---:|---:|---:|']
    for x in d:
        counted=(fmt_ber(x['counted_ber']) if x['bit_errors'] else 'No errors observed')
        name='Unequalized' if x['label']=='raw' else '3-tap FFE'
        lines.append(f'| {name} | {x["height_pct"]:.2f}% | {x["width_ps"]:.2f} ps | {counted} ({x["bit_errors"]:,}/{x["test_bits"]:,}) | {fmt_ber(x["estimated_ber"])} |')
    lines+=['',f'FFE taps at offsets −1, 0, +1 UI: {", ".join(f"{w:+.6f}" for w in d[1]["taps"])}.',
            'Estimated BER is conditional on this model and the PRBS7 pattern. It is not a hardware measurement.',
            'Zero observed errors does not establish zero BER. A single error corresponds to 1 / test bits.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # ASCII terminal summary also works in legacy Windows consoles.
    for x in d:
        print(f'{x["label"]:3}: eye {x["height_pct"]:6.2f}% x {x["width_ps"]:6.2f} ps; '
              f'{x["bit_errors"]:,}/{x["test_bits"]:,} errors; estimated BER {x["estimated_ber"]:.3e}')
    print(f'Files saved in {args.output}')
    return 0

if __name__=='__main__':
    sys.exit(main())
