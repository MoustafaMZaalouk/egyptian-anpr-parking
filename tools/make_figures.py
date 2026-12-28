"""Build the two README figures from the held-out test split of the shipped reader.

    python tools/make_figures.py

Needs the EALPR crops (default data/EALPR, override with EALPR=/path/to/EALPR).
Writes docs/figure_reads.png (three exact reads, three one-character misses)
and docs/figure_plates.png (three exact reads).
"""
import sys, json, os
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.dirname(HERE)); sys.path.insert(0,HERE)
import cv2, numpy as np, torch, ealpr
from PIL import Image, ImageDraw, ImageFont
from tools.train_crnn import CRNN, ALPHABET
from anpr.read_crnn import row_strip, decode_ids, grammar_repair
from anpr.platespec import ARABIC_DIGITS, AR_LETTERS, AR_TO_LAT, AR_NORMALISE
DATA=os.environ.get('EALPR','data/EALPR')
gt=ealpr.gt_plates(DATA); crops=ealpr.plate_crops(DATA)
va=[k for k in sorted(gt) if k in crops and k[0]>=1800 and 3<=len(gt[k]['digits'])<=4 and 2<=len(gt[k]['letters'])<=3]
MODEL=os.path.join(os.path.dirname(HERE),'models','crnn.pt')
blob=torch.load(MODEL,map_location='cpu')
model=CRNN(len(ALPHABET)); model.load_state_dict(blob['state']); model.eval()

VAR={'ھ':'ه','ة':'ه','ي':'ى','ا':'أ'}
def disp(s):
    """display string: digits then letters, variant forms folded to the printed letter."""
    s=''.join(VAR.get(c,c) for c in s)
    d=''.join(c for c in s if c in ARABIC_DIGITS); l=''.join(c for c in s if c in AR_LETTERS)
    return d+' '+(l[::-1])
def latin(s):
    s=''.join(VAR.get(c,c) for c in s)
    m={a:str(i) for i,a in enumerate(ARABIC_DIGITS)}
    return ''.join(m.get(c,c) for c in s if c in ARABIC_DIGITS)+'-'+''.join(AR_TO_LAT.get(c,'?') for c in s if c in AR_LETTERS)
def ned(a,b):
    prev=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        cur=[i]
        for j,cb in enumerate(b,1):
            cur.append(min(prev[j]+1,cur[j-1]+1,prev[j-1]+(ca!=cb)))
        prev=cur
    return prev[-1]

rows=[]
for k in va:
    img=cv2.imread(crops[k]); s=row_strip(img)
    with torch.no_grad(): lg=model(torch.tensor(s,dtype=torch.float32))[0]
    g=decode_ids(lg.argmax(1).tolist()); logp=torch.log_softmax(lg,dim=1).tolist()
    t=grammar_repair(logp,g) if g else g
    rows.append({'key':list(k),'label':gt[k]['ltr'],'read':t,'ok':t==gt[k]['ltr'],'img':img})
ok=sum(1 for r in rows if r['ok'])
print('test split: %d/%d = %.4f plate-exact'%(ok,len(rows),ok/len(rows)))
json.dump([{k:v for k,v in r.items() if k!='img'} for r in rows], open(os.path.join(HERE,'..','docs','reads.json'),'w'), ensure_ascii=False, indent=1)

AR='/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf'; LAT='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
f_ar=ImageFont.truetype(AR,40); f_ar_s=ImageFont.truetype(AR,30)
f_lat=ImageFont.truetype(LAT,26); f_hdr=ImageFont.truetype(LAT,32); f_sm=ImageFont.truetype(LAT,23)

right=[r for r in rows if r['ok']][:3]
wrong=[r for r in rows if not r['ok'] and ned(r['read'],r['label'])==1][:3]
sel=right+wrong
W=1240; pad=30; rh=300; H=160+len(sel)*rh
c=Image.new('RGB',(W,H),(18,20,26)); d=ImageDraw.Draw(c)
d.text((pad,26),"Egyptian plates, read by the system",font=f_hdr,fill=(238,238,242))
d.text((pad,70),"Held-out test plates (228), never trained on. 70.2% read exactly right.",font=f_sm,fill=(150,155,165))
d.text((pad,100),"Arabic as printed, Latin below. Green = exact. Red = wrong, one character off.",font=f_sm,fill=(150,155,165))
y=160
for r in sel:
    okk=r['ok']; img=r['img']; h,w=img.shape[:2]; tw=620; th=int(h*tw/w)
    c.paste(Image.fromarray(cv2.cvtColor(cv2.resize(img,(tw,th)),cv2.COLOR_BGR2RGB)),(pad,y))
    col=(70,220,120) if okk else (240,90,90)
    d.rectangle([pad,y,pad+tw,y+th],outline=col,width=3)
    x=pad+tw+34
    d.text((x,y+2),"CORRECT" if okk else "WRONG",font=f_lat,fill=col)
    d.text((x,y+44),"read",font=f_sm,fill=(150,155,165))
    d.text((x+90,y+30),disp(r['read']) if r['read'] else "-",font=f_ar,fill=col)
    d.text((x+90,y+84),latin(r['read']) if r['read'] else "-",font=f_lat,fill=(170,175,185))
    if not okk:
        d.text((x,y+150),"plate",font=f_sm,fill=(150,155,165))
        d.text((x+150,y+136),disp(r['label']),font=f_ar_s,fill=(235,235,240))
        d.text((x+150,y+186),latin(r['label']),font=f_lat,fill=(170,175,185))
    y+=rh
c.save('docs/figure_reads.png'); print('saved docs/figure_reads.png', c.size)

# figure: three correct reads only, poster style
sel2=right
W=1100; rh=280; H=120+len(sel2)*rh
c=Image.new('RGB',(W,H),(18,20,26)); d=ImageDraw.Draw(c)
d.text((24,22),"Egyptian plate reader - real photos, Arabic first",font=f_hdr,fill=(238,238,242))
d.text((24,62),"Held-out plates from the EALPR street dataset.",font=f_sm,fill=(150,155,165))
y=120
for r in sel2:
    img=r['img']; h,w=img.shape[:2]; tw=560; th=int(h*tw/w)
    c.paste(Image.fromarray(cv2.cvtColor(cv2.resize(img,(tw,th)),cv2.COLOR_BGR2RGB)),(24,y))
    d.rectangle([24,y,24+tw,y+th],outline=(70,220,120),width=3)
    d.text((24+tw+30,y+8),disp(r['read']),font=f_ar,fill=(70,220,120))
    d.text((24+tw+30,y+62),latin(r['read']),font=f_lat,fill=(170,175,185))
    y+=rh
c.save('docs/figure_plates.png'); print('saved', c.size)
