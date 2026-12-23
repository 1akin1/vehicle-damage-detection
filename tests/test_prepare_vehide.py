import json

import pytest
from PIL import Image

from damage_detect.dataset.prepare_vehide import main, merge, photo_series, photo_time, split_images

CATS = [{"id": 1, "name": "broken_lamp"}, {"id": 2, "name": "dent"}]


def img(name, id=1):
    return {"id": id, "file_name": name, "width": 100, "height": 100}


def coco(*names):
    return {
        "categories": CATS,
        "images": [img(n, i) for i, n in enumerate(names, 1)],
        "annotations": [{"id": i, "image_id": i, "category_id": 2, "bbox": [10, 10, 20, 20]}
                        for i in range(1, len(names) + 1)],
    }


def test_photo_time_reads_day_first_and_ignores_prefix():
    assert photo_time("a1b2c07012020_110753image51.jpg").isoformat() == "2020-01-07T11:07:53"
    assert photo_time("z1709741725373_76cf26.jpg") is None
    assert photo_time("99992020_110753image5.jpg") is None


def test_merge_renumbers_ids_and_keeps_boxes_with_their_image():
    m = merge([("train_images", coco("a.jpg", "b.jpg")), ("val_images", coco("c.jpg"))])
    by_id = {i["id"]: i["file_name"] for i in m["images"]}
    assert [by_id[a["image_id"]] for a in m["annotations"]] == [
        "train_images/a.jpg", "train_images/b.jpg", "val_images/c.jpg"]
    assert m["categories"][0]["name"] == "broken lamp"


def test_merge_rejects_duplicate_names():
    with pytest.raises(ValueError, match="duplicate"):
        merge([("train_images", coco("a.jpg")), ("val_images", coco("a.jpg"))])


def test_new_series_starts_only_after_a_long_pause():
    names = ["07012020_100000image1.jpg", "07012020_100400image2.jpg",   # 4 min: same series
             "07012020_101000image3.jpg", "other.jpg"]                   # 6 min: new series
    series, untimed = photo_series([img(n) for n in reversed(names)])
    assert [[i["file_name"] for i in s] for s in series] == [names[:2], [names[2]]]
    assert [i["file_name"] for i in untimed] == ["other.jpg"]


def test_split_keeps_series_together_and_untimed_in_train():
    images = [img(f"07012020_{h:02}{m:02}00image{h}{m}.jpg") for h in range(24) for m in (0, 1, 2, 3)]
    images += [img(f"z{i}.jpg") for i in range(4)]
    splits = split_images(images)
    assert sum(map(len, splits.values())) == 100
    assert splits["val"] and splits["test"]
    hours = {k: {i["file_name"][9:11] for i in v if i["file_name"][0] != "z"} for k, v in splits.items()}
    assert not hours["train"] & hours["val"]
    assert not hours["train"] & hours["test"]
    assert not hours["val"] & hours["test"]
    assert sum(i["file_name"][0] == "z" for i in splits["train"]) == 4
    assert split_images(images) == splits  # same seed, same split


def test_cli_end_to_end(tmp_path):
    src, out = tmp_path / "src", tmp_path / "out"
    parts = {"train": [f"07012020_{h:02}0000image1.jpg" for h in range(20)],
             "val": [f"08012020_{h:02}0000image1.jpg" for h in range(10)]}
    (src / "annotations").mkdir(parents=True)
    for split, names in parts.items():
        (src / f"{split}_images").mkdir()
        (src / f"annotations/coco_{split}.json").write_text(json.dumps(coco(*names)))
        for n in names:
            Image.new("RGB", (100, 100)).save(src / f"{split}_images" / n)

    main(["--src", str(src), "--out", str(out), "--small", "5"])

    counts = {s: len(list((out / "images" / s).iterdir())) for s in ("train", "val", "test")}
    assert counts == {"train": 24, "val": 3, "test": 3}
    assert "test: images/test" in (out / "data.yaml").read_text()
    assert "train: train_small.txt" in (out / "data_small.yaml").read_text()
    small = (out / "train_small.txt").read_text().splitlines()
    assert len(small) == 5 and all((out / p).exists() for p in small)
    with pytest.raises(SystemExit, match="not empty"):
        main(["--src", str(src), "--out", str(out)])
