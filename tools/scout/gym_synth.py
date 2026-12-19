"""合成の体育館：色のちがう複数競技の線・木の床・選手。正解のホモグラフィを残す"""
import numpy as np, cv2, json, sys
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0)
case=sys.argv[1] if len(sys.argv)>1 else 'A'
PPM=50; X0,Y0=-8,-9; WX,WY=25,36          # 上から見た床の画像：Xは-8..17m・Yは-9..27m
def P(x,y): return (int(round((x-X0)*PPM)),int(round((y-Y0)*PPM)))
CFG={
 'A':dict(vb=(40,200,230),bb=(240,240,240),bd=(60,160,60),wood=(120,165,205),cam=(5.5,-7,7.5)),   # バレー黄・バスケ白・バド緑
 'B':dict(vb=(235,235,235),bb=(50,50,200),bd=(230,230,230),wood=(110,150,195),cam=(3.0,-5,6.5)),  # バレー白・バスケ赤・バド白（白が2種）
 'D':dict(vb=(235,235,235),bb=(50,50,200),bd=(230,230,230),wood=(110,150,195),cam=(3.5,-9,7.0)),  # Bと同じ線・手前のエンドラインが入る
 'E':dict(vb=(40,190,235),bb=(235,235,235),bd=(235,235,235),wood=(150,180,210),cam=(4.0,-10,9.0)),  # 明るい床・バレー黄
 'C':dict(vb=(60,90,200),bb=(200,200,200),bd=(80,170,230),wood=(95,140,190),cam=(6.5,-8,8.5)),    # バレー赤橙・バスケ灰・バド黄
}[case]
F=np.zeros((WY*PPM,WX*PPM,3),np.uint8)
# 木の床：Y方向の板・色むら・継ぎ目
base=np.array(CFG['wood'],float)
for i in range(0,WX*PPM,6):
    c=base*rng.uniform(0.85,1.1); F[:,i:i+6]=c
    if rng.random()<0.5: F[:,i]=base*0.7
F=(F.astype(float)+rng.normal(0,6,F.shape)).clip(0,255).astype(np.uint8)
def line(a,b,col,w=0.05):
    cv2.line(F,P(*a),P(*b),col,max(1,int(round(w*PPM))),cv2.LINE_AA)
# バドミントン（横向き・3面）
for yc in (2.0,9.0,16.0):
    x0,x1=-2.2,11.2; ya,yb=yc-3.05,yc+3.05
    for y in (ya,yb,yc-2.59,yc+2.59): line((x0,y),(x1,y),CFG['bd'],0.04)
    for x in (x0,x1,x0+0.76,x1-0.76,4.5-1.98,4.5+1.98): line((x,ya),(x,yb),CFG['bd'],0.04)
    line((x0,yc),(4.5-1.98,yc),CFG['bd'],0.04); line((4.5+1.98,yc),(x1,yc),CFG['bd'],0.04)
# バスケ（縦・28×15）
bx0,bx1,by0,by1=4.5-7.5,4.5+7.5,9-14,9+14
for a,b in [((bx0,by0),(bx1,by0)),((bx0,by1),(bx1,by1)),((bx0,by0),(bx0,by1)),((bx1,by0),(bx1,by1)),((bx0,9),(bx1,9))]: line(a,b,CFG['bb'])
cv2.circle(F,P(4.5,9),int(1.8*PPM),CFG['bb'],3,cv2.LINE_AA)
for yy,s in ((by0,1),(by1,-1)):
    cv2.ellipse(F,P(4.5,yy+s*1.575),(int(6.75*PPM),int(6.75*PPM)),0,0 if s>0 else 180,180 if s>0 else 360,CFG['bb'],3,cv2.LINE_AA)
    cv2.rectangle(F,P(4.5-2.45,yy),P(4.5+2.45,yy+s*5.8),CFG['bb'],3)
# バレー（9×18・センター・アタック）
for a,b in [((0,0),(9,0)),((0,18),(9,18)),((0,0),(0,18)),((9,0),(9,18)),((0,9),(9,9)),((0,6),(9,6)),((0,12),(9,12))]: line(a,b,CFG['vb'])
cv2.imwrite(f'floor_{case}.png',F)
# カメラ（エンドラインの後ろの2階）
W,H=1280,720; f=W/2/np.tan(np.radians(62/2))
C=np.array(CFG['cam'],float); T=np.array([4.5,5.0,0.0])
z=(T-C)/np.linalg.norm(T-C); x=np.cross(z,[0,0,1]); x/=np.linalg.norm(x); y=np.cross(z,x)
R=np.stack([x,y,z]); K=np.array([[f,0,W/2],[0,f,H/2],[0,0,1]])
Pm=K@np.hstack([R,-(R@C)[:,None]])
Hw=Pm[:,[0,1,3]]                          # 床(z=0)の(x,y,1)→画素
S=np.array([[1/PPM,0,X0],[0,1/PPM,Y0],[0,0,1]])  # 床画像の画素→m
img=cv2.warpPerspective(F,Hw@S,(W,H),flags=cv2.INTER_AREA)
# 床より奥（画面の上の方）＝壁・観客席
mask=cv2.warpPerspective(np.full(F.shape[:2],255,np.uint8),Hw@S,(W,H))
wall=np.full((H,W,3),(70,70,80),np.uint8)
for yy in range(0,H,14): wall[yy:yy+3]=(40,40,45)
wall=(wall+rng.normal(0,20,wall.shape)).clip(0,255).astype(np.uint8)
img=np.where(mask[...,None]>0,img,wall)
def proj(x,y,z=0.0):
    p=Pm@[x,y,z,1]; return p[:2]/p[2]
frames=[]
for k in range(15):
    I=img.copy()
    for t in range(12):
        px,py=(rng.uniform(-1,10),rng.uniform(-0.5,8.5)) if t<6 else (rng.uniform(-1,10),rng.uniform(9.5,18.5))
        a=proj(px-0.25,py,0); b=proj(px+0.25,py,1.75)
        col=(30,30,30) if t<6 else (230,230,230)
        cv2.rectangle(I,(int(a[0]),int(b[1])),(int(b[0]),int(a[1])),col,-1)
    I=cv2.GaussianBlur(I,(3,3),0); I=(I+rng.normal(0,4,I.shape)).clip(0,255).astype(np.uint8)
    cv2.imwrite(f'f_{case}_{k:02d}.jpg',I,[cv2.IMWRITE_JPEG_QUALITY,80])
json.dump({'H_world_to_img':Hw.tolist(),'size':[W,H]},open(f'truth_{case}.json','w'))
print(case,'ok')
