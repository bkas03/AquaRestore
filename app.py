"""AquaRestore — interactive classical underwater image enhancement."""
from pathlib import Path
import time
import numpy as np
import pandas as pd
import streamlit as st
from enhancement import PRESETS, Settings, enhance
from image_io import decode_image, resize_for_processing, encode_image
from quality import indicators, full_reference

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="AquaRestore | Underwater Image Enhancement", page_icon="🌊", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1360px; padding-top: 2.4rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right: 1px solid #c4dce2;}
.hero {background: linear-gradient(115deg,#073b4c,#0b6572);color:#fff;padding:27px 32px;
border-radius:16px;margin-bottom:1.2rem;}
.hero h1 {color:#fff;font-size:2.3rem;margin:0;padding:0;letter-spacing:-.04em;}
.hero p {color:#c7e4e8;font-size:1rem;margin:.55rem 0 0;}
.kicker {font-size:.75rem;letter-spacing:.14em;color:#a1d9d9;font-weight:700;text-transform:uppercase;}
[data-testid="stMetric"] {background:#fff;border:1px solid #d8e5ea;border-radius:12px;padding:12px 14px;}
</style>
<div class="hero"><div class="kicker">Image processing · Project 5</div>
<h1>AquaRestore</h1><p>Underwater image enhancement and restoration using classical computer vision.</p></div>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False, max_entries=16)
def run_pipeline(image, settings):
    start = time.perf_counter()
    result, stages = enhance(image, settings, return_stages=True)
    return result, stages, (time.perf_counter()-start)*1000

@st.cache_data(show_spinner=False, max_entries=32)
def cached_indicators(image):
    return indicators(image)

with st.sidebar:
    st.header("Enhancement controls")
    preset = st.selectbox("Preset", list(PRESETS), help="Choose a starting point; fine-tune below.")
    base = PRESETS[preset]
    reset = st.button("Reset to preset", width="stretch")
    controls = [
        ("color","Color correction",base.color,"Reduce blue and green color cast."),
        ("dehaze","Dehazing",base.dehaze,"Reduce modeled green/blue scattering."),
        ("denoise","Noise reduction",base.denoise,"Smooth noise while preserving boundaries."),
        ("contrast","CLAHE contrast",base.contrast,"Improve local luminance contrast."),
        ("sharpen","Sharpening",base.sharpen,"Increase fine-edge contrast."),
    ]
    values = {}
    for field,label,default,help_text in controls:
        key = f"{preset}:{field}"
        if reset:
            st.session_state[key] = default
        values[field] = st.slider(label,0.0,1.0,default,.05,key=key,help=help_text)
    key = f"{preset}:gamma"
    if reset:
        st.session_state[key] = base.gamma
    values["gamma"] = st.slider("Brightness (gamma)",.4,2.5,base.gamma,.05,key=key,help="1 = neutral; above 1 brightens.")
    settings = Settings(**values)
    st.divider()
    st.caption("CPU-only · no network, GPU or trained model needed after installation.")

source, ref_col = st.columns([1.15,1])
with source:
    st.subheader("Source image")
    mode = st.radio("Image source",["Built-in demo","Upload image"],horizontal=True,label_visibility="collapsed")
    uploaded = st.file_uploader("Select an underwater photograph",type=["jpg","jpeg","png","bmp","webp"],disabled=mode=="Built-in demo")
with ref_col:
    st.subheader("Evaluation reference")
    ref_upload = st.file_uploader("Optional aligned reference image",type=["jpg","jpeg","png","bmp","webp"],help="Only use a corresponding clean/reference image of the same scene, with identical original dimensions.")
    st.caption("Optional for your photos. The synthetic demo includes its known reference automatically.")
if mode == "Upload image" and uploaded is None:
    st.info("Upload an underwater photograph to start.")
    st.stop()

try:
    demo = mode == "Built-in demo"
    raw = decode_image((ROOT/"assets/synthetic_underwater.png").read_bytes() if demo else uploaded.getvalue())
    reference_raw = decode_image(ref_upload.getvalue()) if ref_upload else (decode_image((ROOT/"assets/synthetic_reference.png").read_bytes()) if demo else None)
except Exception as exc:
    st.error(f"Unable to decode image: {exc}")
    st.stop()

image = resize_for_processing(raw)
reference = None
if reference_raw is not None:
    if reference_raw.shape == raw.shape:
        reference = resize_for_processing(reference_raw)
    else:
        st.warning("Reference dimensions differ from the source. PSNR and SSIM are disabled.")
if demo:
    st.caption("Synthetic demonstration: an original illustrated reef with simulated color attenuation, haze and noise. Use real UIEB photos for academic evaluation.")
if image.shape != raw.shape:
    st.info("Large input resized to a maximum side of 1600 pixels for responsive CPU processing. Downloads use this processed resolution.")

with st.spinner("Restoring image…"):
    result, stages, duration = run_pipeline(image, settings)
    before, after = cached_indicators(image), cached_indicators(result)

st.divider()
header, meta = st.columns([3,1])
with header:
    st.subheader("Before & after")
with meta:
    st.caption(f"{image.shape[1]} × {image.shape[0]} px  ·  {duration:.0f} ms pipeline")
tab1, tab2, tab3 = st.tabs(["Side by side","Comparison wipe","Processing stages"])
with tab1:
    left,right=st.columns(2)
    left.image(image,caption="Original",width="stretch")
    right.image(result,caption="Enhanced",width="stretch")
with tab2:
    percent=st.slider("Original image coverage (%)",0,100,50)
    split=int(image.shape[1]*percent/100)
    wipe=result.copy()
    wipe[:,:split]=image[:,:split]
    if 0 < split < image.shape[1]:
        wipe[:,max(0,split-1):min(image.shape[1],split+1)] = 255
    st.image(wipe,caption="Original on the left · enhanced on the right",width="stretch")
with tab3:
    chosen=st.selectbox("Inspect a processing step",list(stages),index=len(stages)-1)
    st.image(stages[chosen],caption=chosen,width="stretch")
    st.caption("Denoising → dehazing → color correction → CLAHE → gamma → sharpening")

dl1,dl2,dl3=st.columns([1,1,2])
dl1.download_button("Download enhanced PNG",encode_image(result),"aquarestore_enhanced.png","image/png",width="stretch",type="primary")
dl2.download_button("Download JPEG",encode_image(result,"JPEG"),"aquarestore_enhanced.jpg","image/jpeg",width="stretch")

st.divider()
st.subheader("Image-quality analysis")
a,b,c = st.columns(3)
for col,name,fmt in [(a,"UCIQE (normalized variant)",".3f"),(b,"Contrast (gray std.)",".1f"),(c,"Entropy (bits)",".2f")]:
    col.metric(name,format(after[name],fmt),f"{after[name]-before[name]:+{fmt}}",delta_color="off")
rows=[{"Metric":name,"Original":before[name],"Enhanced":after[name],"Change":after[name]-before[name]} for name in before]
if reference is not None:
    orig_ref,enh_ref=full_reference(image,reference),full_reference(result,reference)
    for name in orig_ref:
        a,b=orig_ref[name],enh_ref[name]
        delta=None if a is None or b is None or not(np.isfinite(a) and np.isfinite(b)) else b-a
        rows.append({"Metric":name,"Original":a,"Enhanced":b,"Change":delta})
    with st.expander("View aligned reference"):
        st.image(reference,caption="Reference image",width="stretch")
else:
    st.info("No aligned reference selected: PSNR and SSIM are not calculated.")
df=pd.DataFrame(rows)
st.dataframe(df,hide_index=True,width="stretch")
dl3.download_button("Download metrics CSV",df.to_csv(index=False).encode(),"aquarestore_metrics.csv","text/csv",width="stretch")
st.caption("UCIQE is a normalized CIELAB-based no-reference indicator. Contrast, entropy and sharpness are descriptive indicators, not guaranteed improvements. Noise and over-saturation can inflate some scores. PSNR/SSIM are only meaningful with aligned reference images.")
with st.expander("RGB intensity distributions"):
    for label,arr in [("Original",image),("Enhanced",result)]:
        st.write(label)
        hist=pd.DataFrame({name:np.bincount(arr[...,i].ravel(),minlength=256)/arr[...,i].size for i,name in enumerate(["Red","Green","Blue"])})
        st.line_chart(hist,color=["#E05252","#32A875","#4086DB"])
