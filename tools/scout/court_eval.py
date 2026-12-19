import sys,glob,json,numpy as np,time
sys.argv=['x']; import court_detect as D
def err(H,T):
    Hi=np.linalg.inv(np.array(H)); e=[]
    for x in np.linspace(0,9,10):
        for y in np.linspace(0,9,10):
            p=T@[x,y,1]; q=Hi@p; e.append(np.hypot(q[0]/q[2]-x,q[1]/q[2]-y))
    return round(float(np.mean(e)),2)
L=np.array([-0.39151223,197.28057821]);R=np.array([0.62283835,368.43609023])
Tr=D.homog([(0,0),(9,0),(9,9),(0,9)],[(np.polyval(L,343.5),343.5),(np.polyval(R,343.5),343.5),(np.polyval(R,217),217),(np.polyval(L,217),217)])
for c in (sys.argv[1:] if len(sys.argv)>1 else ['A','B','C','D','E','real']):
    t=time.time(); pat='real/s*.jpg' if c=='real' else f'f_{c}_*.jpg'
    r=D.detect(sorted(glob.glob(pat)),f'det_{c}.jpg')
    T=Tr if c=='real' else np.array(json.load(open(f'truth_{c}.json'))['H_world_to_img'])
    print(c,[err(H,T) for H in r['tops']],f'{time.time()-t:.0f}s')
