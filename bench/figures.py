"""Regenerate the manuscript figures. No fitting or policy selection."""
from stereo import root,images
import json
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({'font.size':8,'axes.titlesize':9,'axes.labelsize':8,
    'legend.fontsize':7.5,'font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#526074',
    'axes.linewidth':.6,'xtick.major.size':2,'ytick.major.size':2})
dest=root.parent/'paper/fig'
dest.mkdir(exist_ok=True,parents=True)
navy,blue,red,green='#193759','#3179b6','#bf4c23','#007a68'
def save(fig,n):
    fig.savefig(dest/(n+'.pdf'),dpi=300,bbox_inches='tight',pad_inches=.04,metadata={'CreationDate':None})
    plt.close(fig)

def example():
    _,_,_,L,R,D,_,_=next(v for v in images() if v[1]=='Piano')
    u=np.load(root/'cache/Piano.npz')
    i=4190
    x,y,p,s,g=(u[k][i] for k in ('x','y','p','s','truth'))
    print(x,y,p,s,g)
    fig=plt.figure(figsize=(3.32,1.87))
    grid=fig.add_gridspec(2,4,height_ratios=[1.4,1],hspace=.40,wspace=.11)
    for j,I in enumerate([L,R]):
        ax=fig.add_subplot(grid[0,j*2:j*2+2])
        ax.imshow(I,cmap='gray',vmin=0,vmax=255)
        ax.set(xlim=(x-154,x+103),ylim=(y+58,y-58))
        ax.axis('off')
        ax.text(.04,.90,['Left','Right'][j],ha='left',va='top',transform=ax.transAxes,color='white',
          bbox=dict(facecolor=navy,edgecolor='none',pad=1.7))
        ax.scatter(x if not j else x-p[0],y,s=30,facecolors='none',edgecolors='#32ffc8',lw=1.)
        if j: ax.scatter(x-p[1],y,s=26,c='#ff8133',marker='x',lw=1.1)
    for j in range(4):
        ax=fig.add_subplot(grid[1,j])
        a=x if not j else x-p[j-1]
        ax.imshow((L if not j else R)[y-12:y+13,a-12:a+13],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        color=[navy,green,red,navy][j]
        ax.set_title('Query' if not j else f'd = {p[j-1]}',color=color,pad=2,fontsize=8)
        ax.set_xlabel('NCC' if not j else f'{s[j-1]:.3f}',color=color,labelpad=2)
        ax.set(xticks=[],yticks=[])
        for spine in ax.spines.values():spine.set(visible=True,color=color,linewidth=1.1)
    save(fig,'piano')

def bounds():
    r=json.loads((root.parent/'results/finite_range.json').read_text())
    d=json.loads((root.parent/'results/three_state.json').read_text())
    f,axes=plt.subplots(1,2,figsize=(6.65,1.64),layout='constrained')
    ax=axes[0]
    t=np.linspace(-2,2,1000)
    a,b=d['center_cutoff'],d['tail_cutoff']
    for j,u,v,c in [(-1,-2,-b,blue),(0,-a,a,green),(1,b,2,red)]:
        y=np.exp(-.5*((t-j)/.34)**2)/(.34*np.sqrt(2*np.pi))
        ax.plot(t,y,c=c,lw=1.5)
        ax.fill_between(t,0,y,where=(t>=u)&(t<=v),color=c,alpha=.35)
        ax.text(j,1.25,str(j),color=c,ha='center',weight='bold')
    for u,v in [(-b,-a),(a,b)]:
        ax.axvspan(u,v,color='#e5eaf0',zorder=-2)
        ax.text((u+v)/2,1.05,'defer',ha='center',fontsize=7)
    ax.set(xlim=(-2,2),ylim=(0,1.46),xlabel='Observation in offset units',ylabel='Density',title='(a) Optimal three-state rule')
    ax=axes[1]
    x=[z['L'] for z in r['rows'] if z['L']>=4]
    for k,c,m in [('upper',red,'^'),('lower',blue,'o')]:
        ax.plot(x,[z['rate_'+k] for z in r['rows'] if z['L']>=4],m+'-',ms=3.5,c=c,label=k.capitalize()+' bound',lw=1.2)
    ax.axhline(r['limit_rate'],ls='--',lw=1,c=navy,label='Limit')
    ax.set_xscale('log',base=2)
    ax.set(xticks=[4,16,64,256,1024],xticklabels=[4,16,64,256,1024],
           ylabel=r'$-\log V\,/\,L^2$',xlabel='Maximum offset L',title='(b) Expanding range at 1% risk')
    ax.legend(loc='lower right',frameon=False)
    save(f,'law')
def diagnostic():
    r=json.loads((root/'results/diagnostics.json').read_text())
    f,axes=plt.subplots(1,2,figsize=(6.64,1.56),sharey=True,layout='constrained')
    for d,ax,title in zip('ME',axes,['Middlebury','ETH3D']):
        for j,(name,col) in enumerate([('shared',navy),('matched',red),('free',green)]):
            y=100*np.mean([a['coverage'] for a in r if a['ds']==d and a['rule']==name],0)
            b=ax.bar(np.arange(3)+(j-1)*.27,y[:3],.25,color=col,label=['Shared','Matched','Slot-wise'][j])
            ax.bar_label(b,fmt='%.1f',fontsize=6.7)
        ax.set(xticks=[0,1,2],xticklabels=['Slot 1','Slot 2','Slot 3'],ylim=(0,95),title=title)
        ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.25)
    axes[0].set_ylabel('Coverage (%)')
    axes[0].legend(loc='upper right',ncol=3,columnspacing=.8,handlelength=1.,frameon=False)
    save(f,'slots')
def audit():
    records=json.loads((root/'results/external_mean.json').read_text())['rows']
    f,axes=plt.subplots(1,2,figsize=(6.64,1.58),sharey=True,layout='constrained')
    for d,ax,title in zip('ME',axes,['Middlebury','ETH3D']):
        sub=[a for a in records if a['target']==d and a['scorer']=='SG']
        r=sorted([a for a in sub if a['method']=='Ours-Slotwise'],key=lambda a:a['audit'])
        rc=sorted([a for a in sub if a['method']=='CP-Holm-3D-201'],key=lambda a:a['audit'])
        rw=sorted([a for a in sub if a['method']=='WSR-PPR'],key=lambda a:a['audit'])
        get=lambda seq,k:100*np.array([a[k] for a in seq])
        p=get(r,'audit')
        ax.fill_between(p,get(r,'lower'),get(r,'upper'),color='#d4e9f2',label='LP bounds')
        ax.plot(p,get(r,'oracle'),'--',color=navy,label='Oracle')
        ax.errorbar(p,get(r,'mincov'),get(r,'sd'),fmt='o-',capsize=2,ms=3,color=red,label='Measured')
        ax.plot(p,get(rw,'lower'),'^-.' ,ms=3,lw=1.1,color=green,label=r'WSR-PPR $v^-$')
        ax.plot(p,get(rc,'lower'),'s:',ms=3,lw=1.1,color='#6a3d9a',label=r'CP-Holm-3D $v^-$')
        ax.set(xticks=p,ylim=(0,94),xlabel='Audit probability (%)',title=title)
    axes[0].set_ylabel('Minimum coverage (%)')
    h,l=axes[0].get_legend_handles_labels()
    axes[0].legend(h,l,loc='upper right',frameon=False,ncol=3,columnspacing=.6,handlelength=1.1,fontsize=6.7)
    save(f,'audit')
if __name__=='__main__':
    example()
    bounds()
    diagnostic()
    audit()
