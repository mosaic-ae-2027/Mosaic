#!/usr/bin/env python3
"""Plot GPU byte hit difference from LRU and P90 / LRU in stacked panels."""
from __future__ import annotations
import argparse,json,re,hashlib,shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'figures/faiss_hit_tail_microbench/20260910/relative'
STYLE={'LRU':('#666666','o'),'LFU':('#0072B2','s'),'Ours':('#AA3377','^')}
WORKLOADS=['deep_research','search_r1']
LABELS={'deep_research':'DeepResearch','search_r1':'Search-R1'}
COLUMN_WIDTH=3.335
WIDTH,HEIGHT=COLUMN_WIDTH/2,1.85


def plot(data,out):
    out.mkdir(parents=True,exist_ok=True)
    raw=pd.read_csv(data/'matched_summary.csv')
    requests=pd.read_csv(data/'matched_requests.csv')
    assert set(requests.phase)=={'open_loop'}
    assert np.isfinite(requests.latency_ms).all() and (requests.latency_ms>=0).all()
    rows=[];run_rows=[]
    for w in WORKLOADS:
        g=raw[(raw.workload==w)&raw.method.isin(STYLE)].copy()
        assert set(g.method)==set(STYLE) and len(g)==len(STYLE)
        pooled={}
        for r in g.itertuples():
            q=requests[(requests.workload==w)&(requests.arm==r.arm)]
            assert len(q)==r.requests and q.replicate.nunique()==r.repeats
            # Verify the grouping and metric definition against the accepted summaries.
            hit=100*q.gpu_hit_bytes.sum()/q.probe_demand_bytes.sum()
            assert np.isclose(hit,r.byte_hit_percent,rtol=1e-12,atol=1e-10)
            assert np.isclose(np.percentile(q.latency_ms,99,method='linear'),r.p99_ms,rtol=1e-12,atol=1e-8)
            pooled[r.method]=float(np.percentile(q.latency_ms,90,method='linear'))
            for replicate,qr in q.groupby('replicate'):
                run_rows.append(dict(workload=w,method=r.method,replicate=int(replicate),
                    byte_hit_percent=100*qr.gpu_hit_bytes.sum()/qr.probe_demand_bytes.sum(),
                    p90_ms=float(np.percentile(qr.latency_ms,90,method='linear')),requests=len(qr)))
        reference=pooled['LRU'];assert reference>0
        g=g.drop(columns=['p95_ms','p99_ms'])
        g['p90_ms']=g.method.map(pooled)
        g['reference_method']='LRU';g['reference_p90_ms']=reference
        g['normalized_p90']=g.p90_ms/reference
        g['reference_byte_hit_percent']=float(g.loc[g.method=='LRU','byte_hit_percent'].iloc[0])
        g['hit_delta_pp']=g.byte_hit_percent-g.reference_byte_hit_percent
        rows.append(g)
    normalized=pd.concat(rows,ignore_index=True)
    runs=pd.DataFrame(run_rows)
    refs=normalized[normalized.method=='LRU'].set_index('workload').p90_ms
    runs['reference_method']='LRU';runs['reference_p90_ms']=runs.workload.map(refs)
    runs['normalized_p90']=runs.p90_ms/runs.reference_p90_ms
    hit_refs=normalized[normalized.method=='LRU'].set_index('workload').byte_hit_percent
    runs['reference_byte_hit_percent']=runs.workload.map(hit_refs)
    runs['hit_delta_pp']=runs.byte_hit_percent-runs.reference_byte_hit_percent
    assert (normalized.loc[normalized.method=='LRU','hit_delta_pp']==0).all()
    normalized.to_csv(out/'normalized_summary.csv',index=False)
    runs.to_csv(out/'normalized_repeats.csv',index=False)
    if data != out:
        for name in ['matched_summary.csv','matched_repeats.csv','matched_requests.csv']:
            if (data/name).exists():shutil.copy2(data/name,out/name)
    plotted=normalized
    methods=list(STYLE)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.labelsize':7.5,
        'axes.titlesize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,
        'axes.linewidth':.5,'axes.edgecolor':'black','xtick.major.width':.5,'ytick.major.width':.5,
        'xtick.major.size':2,'ytick.major.size':2,'xtick.major.pad':2,'ytick.major.pad':2,
        'axes.labelpad':1.5,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':400})
    # Match the reference's physical font sizes; do not shrink a full-column PDF.
    fig=plt.figure(figsize=(WIDTH,HEIGHT),dpi=200)
    axes=[fig.add_axes([.37/WIDTH,bottom/HEIGHT,(WIDTH-.39)/WIDTH,.55/HEIGHT])
          for bottom in [1.015,.285]]
    all_hits=np.r_[plotted.hit_delta_pp,runs.hit_delta_pp]
    all_p90=np.r_[plotted.normalized_p90,runs.normalized_p90]
    xlo=float(all_hits.min())-2;xhi=float(all_hits.max())+2
    ylo=max(0,min(.70,float(all_p90.min())-.12));yhi=max(1.12,float(all_p90.max())+.12)
    for ax,w in zip(axes,WORKLOADS):
        g=plotted[plotted.workload==w].set_index('method')
        ax.axhline(1,color='#bbbbbb',lw=.5,ls=(0,(3,3)),zorder=1)
        ax.axvline(0,color='#bbbbbb',lw=.5,ls=(0,(3,3)),zorder=1)
        for method in methods:
            if method not in g.index:continue
            r=g.loc[method];color,marker=STYLE[method]
            if not runs.empty:
                rr=runs[(runs.workload==w)&(runs.method==method)]
                ax.scatter(rr.hit_delta_pp,rr.normalized_p90,
                    s=26,marker=marker,facecolor='none',edgecolor=color,lw=.65,zorder=3)
            ax.scatter([r.hit_delta_pp],[r.normalized_p90],s=11,marker=marker,color=color,edgecolor='none',lw=0,zorder=4)
        if 'Ours' in g.index:
            r=g.loc['Ours'];ax.annotate('',xy=(r.hit_delta_pp,r.normalized_p90),xytext=(0,1),arrowprops=dict(arrowstyle='->',color='#999999',lw=.7,shrinkA=6,shrinkB=6),zorder=2)
        ax.set_title(LABELS[w],pad=2);ax.set(xlim=(xlo,xhi),ylim=(ylo,yhi))
        ax.set_xticks([v for v in range(-100,101,5) if xlo<=v<=xhi])
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v,pos:'0' if v==0 else f'{v:+g}'))
        locator=matplotlib.ticker.MaxNLocator(nbins=4,steps=[1,2,5,10])
        yticks=sorted(set([round(float(v),12) for v in locator.tick_values(ylo,yhi) if ylo<=v<=yhi]+[1.0]))
        ax.set_yticks(yticks)
        for spine in ax.spines.values():spine.set_visible(True)
        ax.grid(axis='y',lw=.4,alpha=.13)
    for ax in axes:ax.set_ylabel('Norm. P90')
    axes[0].tick_params(labelbottom=False)
    axes[1].set_xlabel('Δ GPU byte hit (%)')
    handles=[Line2D([],[],ls='none',marker=STYLE[m][1],color=STYLE[m][0],ms=4,label=m) for m in methods]
    fig.legend(handles=handles,ncol=len(handles),loc='upper center',bbox_to_anchor=(.5,.985),frameon=False,
        fontsize=6.5,handlelength=.7,handletextpad=.35,columnspacing=.65,borderpad=0,borderaxespad=0)
    fig.canvas.draw();renderer=fig.canvas.get_renderer();texts=[]
    for ax in axes:
        texts += [ax.title,ax.xaxis.label,ax.yaxis.label]
        for axis in [ax.xaxis,ax.yaxis]:
            lo,hi=sorted(axis.get_view_interval())
            for t in axis.get_major_ticks():
                if lo<=t.get_loc()<=hi:texts += [t.label1,t.label2]
    texts += list(fig.legends[0].get_texts());boxes=[]
    for text in texts:
        if not text.get_visible() or not text.get_text():continue
        box=text.get_window_extent(renderer)
        assert box.x0>=0 and box.y0>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height,('clipped text',text.get_text())
        for label,other in boxes:assert not box.overlaps(other),(label,text.get_text())
        boxes.append((text.get_text(),box))
    for ax in axes:
        panel=ax.get_window_extent(renderer)
        for label,box in boxes:
            assert not box.overlaps(panel),('text inside plot',label)
        for collection in ax.collections:
            for point in collection.get_offsets():
                assert ax.get_xlim()[0]<=point[0]<=ax.get_xlim()[1] and ax.get_ylim()[0]<=point[1]<=ax.get_ylim()[1],('clipped data',point)
    # Fixed PDF media box preserves half-column width and native 7–7.5 pt text.
    for ext in ['pdf','png','svg']:fig.savefig(out/f'faiss_hit_tail_relative.{ext}',facecolor='white')
    pdf=(out/'faiss_hit_tail_relative.pdf').read_bytes();media=re.search(rb'/MediaBox\s*\[([^]]+)\]',pdf)
    box=list(map(float,media.group(1).split()));assert b'/Subtype /Type3' not in pdf
    (out/'render_validation.json').write_text(json.dumps({'valid':True,'normalization':'P90 divided by pooled LRU P90 within each workload; hit is the percentage-point difference from pooled LRU',
        'latency_percentile':90,'quantile_interpolation':'linear','reference_method':'LRU',
        'hit_axis':'GPU byte hit minus pooled LRU hit, in percentage points','hit_zero_reference':'LRU',
        'hit_difference_formula':'byte_hit_percent - reference_byte_hit_percent','x_zero_baseline_drawn':True,
        'x_limits':[xlo,xhi],'y_limits':[ylo,yhi],'baseline_annotation_in_legend':False,
        'request_rows_verified':len(requests),'request_sha256':hashlib.sha256((data/'matched_requests.csv').read_bytes()).hexdigest(),
        'layout':'two vertically stacked workload panels','reference_column_width_inches':COLUMN_WIDTH,
        'width_fraction_of_column':.5,'shared_bottom_xlabel':True,'no_clipped_text_or_data':True,
        'font_sizes_pt':{'ticks':7,'axis_labels':7.5,'workload_titles':7.5,'legend':6.5},
        'same_axis_limits_across_workloads':True,'methods':methods,'no_text_below_xaxis_labels':True,'no_text_overlap':True,
        'pdf_size_inches':[(box[2]-box[0])/72,(box[3]-box[1])/72],'fonts':'DejaVu Sans TrueType','fixed_page_size':True},indent=2)+'\n')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,default=DEFAULT)
    a=p.parse_args();plot(a.data.resolve(),a.output.resolve());print(a.output.resolve())

if __name__=='__main__':main()
