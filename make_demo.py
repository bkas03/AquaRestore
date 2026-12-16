"""Generate an original synthetic fish/reef scene and simulated degradation."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent / "assets"


def create_demo():
    rng = np.random.default_rng(42)
    w, h = 1000, 660
    yy, xx = np.mgrid[:h, :w]
    v = yy/h
    glow = np.exp(-((xx-w*.32)/(w*.55))**2)*(1-v)
    bg = np.stack([15+24*glow+20*v, 65+80*glow-20*v, 88+90*glow-10*v], axis=-1)
    scene = Image.fromarray(np.clip(bg, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(scene)
    # Ocean floor, pebble texture and seagrass.
    d.polygon([(0, 530), (160, 500), (320, 560), (550, 515), (760, 545), (1000, 500), (1000, 660), (0, 660)], fill=(106, 111, 91))
    for _ in range(175):
        x, y = int(rng.integers(w)), int(rng.integers(565,h))
        r = int(rng.integers(2, 15))
        d.ellipse((x-r,y-r//2,x+r,y+r//2), fill=tuple(map(int,rng.integers(75,155,3))))
    for x in [30, 65, 180, 245, 690, 830, 900, 970]:
        for _ in range(6):
            y = int(rng.integers(540,650))
            endx = int(x+rng.integers(-35,36))
            endy = y-int(rng.integers(50,160))
            d.line([(x,y), (x+12,y-35), (endx,endy)], fill=(36,116,79),width=7)
    # Stylized coral branches.
    for x,y,col in [(115,600,(232,96,78)),(815,620,(210,127,102)),(930,640,(177,72,108)),(310,650,(227,151,76))]:
        d.line((x,y,x,y-110), fill=col,width=16)
        for i in range(5):
            by=y-25-i*17
            dx=(-1 if i%2 else 1)*int(rng.integers(24,54))
            d.line([(x,by),(x+dx,by-20),(x+dx,by-45)],fill=col,width=9,joint="curve")
    def fish(cx,cy,s,color,flip=1):
        rx,ry=70*s,36*s
        def pt(x,y): return (cx+flip*x*s,cy+y*s)
        d.polygon([pt(-52,0),pt(-108,-39),pt(-108,39)],fill=color)
        d.ellipse((cx-rx,cy-ry,cx+rx,cy+ry),fill=color,outline=(40,65,72),width=max(1,int(3*s)))
        d.polygon([pt(-10,-26),pt(12,-52),pt(40,-24)],fill=(230,175,85))
        for a in [-32, 3]:
            x=cx+flip*a*s
            d.ellipse((x-5*s,cy-ry*.85,x+5*s,cy+ry*.85),fill=(244,231,186))
        x,y=pt(43,-5)
        d.ellipse((x-7*s,y-7*s,x+7*s,y+7*s),fill=(16,28,38))
    fish(420,275,1.4,(232,126,43))
    fish(710,380,.9,(207,184,72),-1)
    fish(775,180,.6,(196,128,75),-1)
    fish(195,150,.52,(195,174,80))
    for x,y,r in [(490,130,8),(540,85,12),(590,35,6),(720,270,8)]:
        d.ellipse((x-r,y-r,x+r,y+r),outline=(135,202,218),width=2)
    x=np.asarray(scene.filter(ImageFilter.GaussianBlur(.35)),dtype=np.float32)/255
    # RGB selective attenuation, blue-green backscatter and sensor noise.
    transmission=np.array([.38,.66,.78],dtype=np.float32)
    ambient=np.array([.10,.49,.66],dtype=np.float32)
    degraded=x*transmission + ambient*(1-transmission)
    degraded=degraded*.92 + rng.normal(0,.009,x.shape)
    ROOT.mkdir(exist_ok=True)
    scene.save(ROOT/"synthetic_reference.png")
    Image.fromarray(np.clip(np.rint(degraded*255),0,255).astype("uint8")).save(ROOT/"synthetic_underwater.png")


if __name__ == "__main__":
    create_demo()
