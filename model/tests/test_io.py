import io

import numpy as np
import pytest
from PIL import Image

from mammo_model.io import decode_image
from mammo_model.testing import make_phantom


def test_16bit_tiff_is_windowed():
    buf = io.BytesIO()
    Image.fromarray(make_phantom().astype(np.uint16) * 64).save(buf, format="TIFF")
    decoded = decode_image(buf.getvalue())
    assert decoded.bit_depth == 16 and decoded.gray.max() == 255 and decoded.gray.min() == 0


@pytest.mark.parametrize("photometric", ["MONOCHROME2", "MONOCHROME1"])
def test_dicom_keeps_tissue_bright(photometric):
    pytest.importorskip("pydicom")
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    phantom = make_phantom()
    arr = phantom.astype(np.uint16) * 16
    if photometric == "MONOCHROME1":
        arr = 4095 - arr
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.1.2"
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Rows, ds.Columns = arr.shape
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, photometric
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 12, 11, 0
    ds.PatientName = "Should^NotLeak"
    ds.PixelData = arr.tobytes()
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    decoded = decode_image(buf.getvalue())
    breast = phantom > 50
    assert decoded.source_format == "dicom" and decoded.bit_depth == 12
    assert decoded.gray[breast].mean() > decoded.gray[~breast].mean() + 50
    assert not hasattr(decoded, "dataset")          # header tags are dropped at decode time


def test_oversized_images_are_rejected_not_crashing(monkeypatch):
    import mammo_model.io as mio
    from mammo_model.io import UnsupportedImageError

    buf = io.BytesIO()
    Image.fromarray(make_phantom()).save(buf, format="PNG")
    monkeypatch.setattr(mio, "MAX_PIXELS", 1000)                 # our own limit
    with pytest.raises(UnsupportedImageError, match="limit"):
        decode_image(buf.getvalue())
    monkeypatch.setattr(mio, "MAX_PIXELS", 10**9)
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)         # Pillow's decompression-bomb guard
    with pytest.raises(UnsupportedImageError):
        decode_image(buf.getvalue())
