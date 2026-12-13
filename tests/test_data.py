import pathlib

from PIL import Image

from captcha.data import CaptchaDataset


def test_dataset_reads_csv_and_image(tmp_path: pathlib.Path):
    image = Image.new("RGB", (90, 58), (255, 255, 255))
    image_path = tmp_path / "sample.png"
    image.save(image_path)

    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("path,label\nsample.png,8610\n", encoding="utf-8")

    dataset = CaptchaDataset(csv_path, root=tmp_path, width=90, height=58)
    sample, target = dataset[0]
    assert sample.shape == (3, 58, 90)
    assert target.tolist() == [8, 6, 1, 0]


def test_dataset_rejects_bad_label(tmp_path: pathlib.Path):
    csv_path = tmp_path / "labels.csv"
    csv_path.write_text("path,label\nsample.png,12a\n", encoding="utf-8")
    try:
        CaptchaDataset(csv_path, root=tmp_path)
    except ValueError:
        return
    raise AssertionError("bad label should raise ValueError")
