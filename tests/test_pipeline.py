from pathlib import Path
import numpy as np
import pytest
from enhancement import Settings, PRESETS, enhance, color_correct
from image_io import decode_image, encode_image, resize_for_processing
from quality import indicators, full_reference

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture
def image():
    return np.random.default_rng(7).integers(0,256,(64,96,3),dtype=np.uint8)

@pytest.mark.parametrize("preset", list(PRESETS))
def test_presets(preset,image):
    snapshot=image.copy()
    result,stages=enhance(image,PRESETS[preset],True)
    assert result.shape==image.shape and result.dtype==np.uint8
    assert len(stages)==7
    assert np.array_equal(image,snapshot)
    assert np.array_equal(result,stages["Enhanced"])


def test_bypass(image):
    assert np.array_equal(enhance(image,Settings(0,0,0,0,0,1)),image)

@pytest.mark.parametrize("shape",[(1,1,3),(2,12,3),(8,8,3),(40,60,3)])
def test_tiny_and_flat(shape):
    image=np.full(shape,100,np.uint8)
    output=enhance(image)
    assert output.shape==shape
    assert all(np.isfinite(list(indicators(output).values())))


def test_color_cast():
    image=np.tile(np.array([32,105,150],np.uint8),(64,64,1))
    before=image.mean(axis=(0,1)).std()
    after=color_correct(image,1).mean(axis=(0,1)).std()
    assert after<before


def test_io(image):
    assert np.array_equal(decode_image(encode_image(image)),image)
    assert resize_for_processing(image,48).shape==(32,48,3)
    assert decode_image(encode_image(image,"JPEG")).shape==image.shape
    with pytest.raises(Exception):
        decode_image(b"not an image")


def test_reference(image):
    scores=full_reference(image,image)
    assert scores["PSNR (dB)"]==float("inf")
    assert scores["SSIM"]==pytest.approx(1)
    with pytest.raises(ValueError):
        full_reference(image,image[:-1])


def test_invalid():
    with pytest.raises(ValueError):
        enhance(np.zeros((10,10),np.uint8))
    with pytest.raises(ValueError):
        Settings(color=2)


def test_demo():
    source=decode_image((ROOT/"assets/synthetic_underwater.png").read_bytes())
    ref=decode_image((ROOT/"assets/synthetic_reference.png").read_bytes())
    output=enhance(source)
    assert not np.array_equal(source,output)
    scores=full_reference(output,ref)
    assert np.isfinite(scores["PSNR (dB)"])
    assert -1 <= scores["SSIM"] <= 1
