"""色に頼らずバレーのコート（9×18）を見つける。中央値の絵→細い線の画素→直線の候補→
バレーのコートの形（エンド・アタック・センター）に一番よく合う組を選ぶ→画素に当てて仕上げる"""
import numpy as np, cv2, itertools, json, sys, glob
YS=[0,6,9,12,18]
MODEL=[((0,y),(9,y)) for y in YS]+[((0,0),(0,18)),((9,0),(9,18))]

def median_frame(paths):
    fr=[cv2.imread(p) for p in paths]; return np.median(np.stack(fr),axis=0).astype(np.uint8)

def line_mask(M):
    lab=cv2.cvtColor(M,cv2.COLOR_BGR2LAB).astype(np.float32)
    bg=np.stack([cv2.medianBlur(lab[...,i].astype(np.uint8),21) for i in range(3)],-1).astype(np.float32)
    d=lab-bg; D=np.sqrt(0.5*d[...,0]**2+2*d[...,1]**2+2*d[...,2]**2)
    m0=(D>max(14,np.percentile(D,90))).astype(np.uint8)
    tex=cv2.blur(m0.astype(np.float32),(31,31))>0.3                   # 細かい模様だらけの所（観客席など）
    thr=max(14,np.percentile(D[~tex],90)) if (~tex).sum()>1000 else 14
    m=((D>thr)&~tex).astype(np.uint8)*255
    blob=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))   # 太い塊（選手の残り等）は除く
    return cv2.subtract(m,blob),lab

def candidates(mask,lab):
    seg=cv2.HoughLinesP(mask,1,np.pi/720,60,minLineLength=50,maxLineGap=8)
    L=[]
    for x1,y1,x2,y2 in (seg.reshape(-1,4) if seg is not None else []):
        th=np.arctan2(y2-y1,x2-x1); n=np.array([-np.sin(th),np.cos(th)]); r=n@[x1,y1]
        if r<0: n,r=-n,-r
        L.append([n[0],n[1],r,np.hypot(x2-x1,y2-y1)])
    L.sort(key=lambda t:-t[3]); out=[]
    for a in L:   # 似た線をまとめる
        for b in out:
            if abs(a[0]*b[0]+a[1]*b[1])>np.cos(np.radians(1.2)) and abs(a[2]-b[2])<5: b[3]+=a[3]; break
        else: out.append(list(a))
    # まとめた線を、近く（2画素以内）の線の画素で当て直す（Houghの線は少しずれる）
    ys,xs=np.nonzero(mask); P=np.c_[xs,ys].astype(np.float32)
    fit=[]
    for n0,n1,r,ln in out[:60]:
        d=np.abs(P[:,0]*n0+P[:,1]*n1-r); sel=P[d<2.5]
        if len(sel)<30: continue
        vx,vy,cx,cy=cv2.fitLine(sel,cv2.DIST_HUBER,0,0.01,0.01).ravel()
        n=np.array([-vy,vx]); rr=n@[cx,cy]
        if rr<0: n,rr=-n,-rr
        fit.append([n[0],n[1],rr,ln])
    return fit

def inter(a,b):
    A=np.array([[a[0],a[1]],[b[0],b[1]]]); 
    if abs(np.linalg.det(A))<1e-6: return None
    return np.linalg.solve(A,[a[2],b[2]])

def homog(src,dst):
    A=[]
    for (x,y),(u,v) in zip(src,dst):
        A+= [[x,y,1,0,0,0,-u*x,-u*y,-u],[0,0,0,x,y,1,-v*x,-v*y,-v]]
    _,_,V=np.linalg.svd(np.array(A,float)); H=V[-1].reshape(3,3); return H/H[2,2]

PTS=[];OWN=[]
for k,((x0,y0),(x1,y1)) in enumerate(MODEL):
    n=int(max(abs(x1-x0),abs(y1-y0))/0.1)+1
    for t in np.linspace(0,1,n): PTS.append((x0+(x1-x0)*t,y0+(y1-y0)*t)); OWN.append(k)
PTS=np.array(PTS); OWN=np.array(OWN)

FS=np.exp(np.linspace(np.log(0.3),np.log(6),120))
def focal(H,W,Hh):
    """本物のカメラなら、焦点距離fをうまく選ぶと Hの2列が「直交して長さが同じ」になる。
    いちばん合うfと、そのときのずれ（0なら完全）を返す。画素は正方形・中心は画面の真ん中と仮定"""
    T=np.array([[1,0,-W/2],[0,1,-Hh/2],[0,0,1.0]]); G=T@H; a,b=G[:,0],G[:,1]
    f=FS*W
    A=np.c_[a[0]/f,a[1]/f,np.full_like(f,a[2])]; B=np.c_[b[0]/f,b[1]/f,np.full_like(f,b[2])]
    na,nb=np.linalg.norm(A,axis=1),np.linalg.norm(B,axis=1)
    res=np.abs((A*B).sum(1)/(na*nb))+np.abs(np.log(na/nb))
    i=int(np.argmin(res)); return f[i],float(res[i])

def score(H,dil,lab,W,Hh,C=None):
    fo=focal(H,W,Hh)
    if fo[1]>0.3: return -1,None
    p=H@np.c_[PTS,np.ones(len(PTS))].T
    if np.any(p[2]<=0): return -1,None
    q=H@np.array([[0,9,9,0],[0,0,9,9],[1,1,1,1]],float); q=(q[:2]/q[2]).T
    a_,b_=q[2]-q[0],q[3]-q[1]; area=0.5*abs(a_[0]*b_[1]-a_[1]*b_[0])
    if not (0.04*W*Hh<area<6*W*Hh): return -1,None
    if not (q[0][1]>q[3][1] and q[1][1]>q[2][1] and q[0][0]<q[1][0] and q[3][0]<q[2][0]): return -1,None
    if np.hypot(*(q[2]-q[3]))>np.hypot(*(q[1]-q[0])): return -1,None   # 奥（センター）の幅は手前（エンド）より狭い
    u,v=p[0]/p[2],p[1]/p[2]; ok=(u>=2)&(u<W-2)&(v>=2)&(v<Hh-2)
    ui,vi=u[ok].astype(int),v[ok].astype(int); hit=dil[vi,ui]>0; own=OWN[ok]
    per=[];cols=[];good=0
    for k,((x0,y0),(x1,y1)) in enumerate(MODEL):
        s=own==k
        if s.sum()<15: continue
        hf=hit[s].mean(); per.append(round(float(hf),2))
        # 画像の中の直線として、候補の線のどれかと重なるか（角度1度・距離3画素）
        e0=H@[x0,y0,1]; e1=H@[x1,y1,1]; e0=e0[:2]/e0[2]; e1=e1[:2]/e1[2]
        th=np.arctan2(e1[1]-e0[1],e1[0]-e0[0]); n=np.array([-np.sin(th),np.cos(th)])
        mid=np.c_[ui[s],vi[s]].mean(0)
        m=any(abs(n[0]*c[0]+n[1]*c[1])>np.cos(np.radians(1.0)) and abs(np.sign(n@c[:2])*(n@mid)-c[2])<3.5 for c in C)
        if m and hf>0.7:
            good+=1; hh=hit&s
            if hh.sum()>5: cols.append(lab[vi[hh],ui[hh]].mean(0))
    if len(per)<4: return -1,None
    sc=good+0.5*np.mean(per)
    if len(cols)>=3:
        c=np.array(cols); sc-=np.sqrt(((c-c.mean(0))**2).sum(1)).mean()/30
    m=H@[4.5,4.5,1]; sc-=1.5*abs(m[0]/m[2]-W/2)/(W/2)      # 撮る人は手前のコートを真ん中に入れる
    sc-=6*fo[1]                       # 焦点距離がそろうほど本物のカメラらしい
    return sc,per

def refine(H,mask,iters=3):
    """モデルの線の近く（±4画素）にある線の画素から、各線の位置を当て直してHを作り直す"""
    ys,xs=np.nonzero(mask); P=np.c_[xs,ys].astype(float)
    Hi=np.linalg.inv(H)
    for _ in range(iters):
        q=Hi@np.c_[P,np.ones(len(P))].T; wx,wy=q[0]/q[2],q[1]/q[2]
        src=[];dst=[]
        for (x0,y0),(x1,y1) in MODEL:
            if y0==y1:   # 横の線
                sel=(np.abs(wy-y0)<0.25)&(wx>-0.1)&(wx<9.1)
            else:
                sel=(np.abs(wx-x0)<0.2)&(wy>-0.1)&(wy<18.1)
            if sel.sum()<20: continue
            # 画像の中で直線を当て、その直線上で世界の点を対応させる
            pts=P[sel]; vx,vy,cx,cy=cv2.fitLine(pts.astype(np.float32),cv2.DIST_HUBER,0,0.01,0.01).ravel()
            ww=np.c_[wx[sel],wy[sel]]
            for t in np.linspace(0.1,0.9,5):
                w=np.quantile(ww,t,axis=0) if y0==y1 else None
                if y0==y1: wpt=(np.quantile(wx[sel],t),y0)
                else: wpt=(x0,np.quantile(wy[sel],t))
                g=H@[wpt[0],wpt[1],1]; g=g[:2]/g[2]
                # 当てた直線へ足を下ろす
                d=np.array([vx,vy]); c=np.array([cx,cy]); proj=c+d*((g-c)@d)
                src.append(wpt); dst.append(proj)
        if len(src)<8: break
        # 線の上での位置ずれは許す＝点と線の距離を小さくするよう数回まわす
        H=homog(src,dst); Hi=np.linalg.inv(H)
    return H

def detect(paths,dbg=None):
    M=median_frame(paths); Hh,W=M.shape[:2]
    mask,lab=line_mask(M); dil=cv2.dilate(mask,np.ones((5,5),np.uint8))
    C=candidates(mask,lab)
    cross=[c for c in C if abs(c[1])>np.cos(np.radians(35))][:18]   # 横に近い線（法線が縦）
    longl=[c for c in C if abs(c[1])<=np.cos(np.radians(35))][:18]
    hyp=[]
    for a,b in itertools.combinations(longl,2):
        for c,d in itertools.combinations(cross,2):
            P=[inter(a,c),inter(b,c),inter(a,d),inter(b,d)]
            if any(p is None for p in P): continue
            (pac,pbc,pad,pbd)=P
            if pac[0]>pbc[0]: pac,pbc,pad,pbd=pbc,pac,pbd,pad
            if (pac[1]+pbc[1])<(pad[1]+pbd[1]): pac,pbc,pad,pbd=pad,pbd,pac,pbc
            for ya,yb in itertools.combinations(YS,2):
                H=homog([(0,ya),(9,ya),(0,yb),(9,yb)],[pac,pbc,pad,pbd])
                s,per=score(H,dil,lab,W,Hh,C)
                if s>0: hyp.append((s,H))
    hyp.sort(key=lambda t:-t[0])
    ref=[]
    for s0,H in hyp[:120]:            # 上位を画素に当てて仕上げ、もう一度比べる
        H2=refine(H,mask); s2,per2=score(H2,dil,lab,W,Hh,C)
        ref.append((s2,H2,per2) if s2>=s0 else (s0,H,score(H,dil,lab,W,Hh,C)[1]))
    ref.sort(key=lambda t:-t[0])
    top=[]                            # 形のちがう候補を上から6つ
    for s_,H_,p_ in ref:
        q=H_@np.array([[0,9,9,0],[0,0,9,9],[1,1,1,1]],float); q=(q[:2]/q[2]).T
        if all(np.abs(q-t[3]).max()>15 for t in top): top.append((s_,H_,p_,q))
        if len(top)==6: break
    if not top: return None
    s,H2,per,_=top[0]
    if dbg:
        V=M.copy()
        for (x0,y0),(x1,y1) in MODEL:
            p=[H2@[x0,y0,1],H2@[x1,y1,1]]; p=[(int(q[0]/q[2]),int(q[1]/q[2])) for q in p]
            cv2.line(V,p[0],p[1],(255,0,255),2)
        cv2.imwrite(dbg,V); cv2.imwrite(dbg.replace('.jpg','_mask.png'),mask)
        tiles=[]
        for k,(s_,H_,p_,q) in enumerate(top):
            V=M.copy()
            for (x0,y0),(x1,y1) in MODEL:
                p=[H_@[x0,y0,1],H_@[x1,y1,1]]; p=[(int(t[0]/t[2]),int(t[1]/t[2])) for t in p]
                cv2.line(V,p[0],p[1],(255,0,255),3)
            cv2.putText(V,f'{k+1}',(20,80),cv2.FONT_HERSHEY_SIMPLEX,3,(0,255,255),6)
            tiles.append(cv2.resize(V,(640,360)))
        while len(tiles)%2: tiles.append(np.zeros_like(tiles[0]))
        cv2.imwrite(dbg.replace('.jpg','_top.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,len(tiles),2)]))
    return dict(tops=[t[1].tolist() for t in top],H=H2.tolist(),score=float(s),per=[round(float(x),2) for x in per],ncross=len(cross),nlong=len(longl))

if __name__=='__main__':
    case=sys.argv[1]
    r=detect(sorted(glob.glob(f'f_{case}_*.jpg')),f'det_{case}.jpg')
    print(json.dumps({k:v for k,v in r.items() if k!='H'}))
    if len(sys.argv)<3:
        T=np.array(json.load(open(f'truth_{case}.json'))['H_world_to_img']); H=np.array(r['H'])
        # 正解との差：手前コートの格子の点を、検出Hの逆で床に戻したときのずれ（m）
        Hi=np.linalg.inv(H); err=[]
        for x in np.linspace(0,9,10):
            for y in np.linspace(0,9,10):
                p=T@[x,y,1]; q=Hi@p; err.append(np.hypot(q[0]/q[2]-x,q[1]/q[2]-y))
        print(case,'手前コートのずれ 平均%.2fm 最大%.2fm'%(np.mean(err),np.max(err)))
