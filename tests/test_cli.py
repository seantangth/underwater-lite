import numpy as np
from PIL import Image

from underwater_lite.cli import main


def test_cli_folder(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    (src / "sub").mkdir(parents=True)
    rng = np.random.default_rng(1)
    for name, shape in [("a.jpg", (240, 320)), ("b.png", (320, 240)), ("sub/c.png", (100, 100))]:
        Image.fromarray((rng.random(shape + (3,)) * 255).astype(np.uint8)).save(src / name)
    (src / "notes.txt").write_text("not an image")

    assert main([str(src), str(out), "--overlay", "--threads", "1"]) == 0
    assert sorted(p.name for p in out.iterdir() if p.is_file()) == [
        "a_mask.png", "a_overlay.jpg", "a_restored.png", "b_mask.png", "b_overlay.jpg", "b_restored.png"]
    assert Image.open(out / "b_restored.png").size == (240, 320)
    assert Image.open(out / "a_mask.png").mode == "P"

    assert main([str(src), str(out / "r"), "--recursive", "--no-mask", "--fit", "pad"]) == 0
    assert (out / "r" / "sub" / "c_restored.png").is_file()
    assert not (out / "r" / "a_mask.png").exists()


def test_cli_single_file(tmp_path):
    f = tmp_path / "one.png"
    Image.fromarray(np.full((64, 96, 3), 90, np.uint8)).save(f)
    assert main([str(f), str(tmp_path / "o"), "--sharpen", "0", "--class-bias", "leaderboard"]) == 0
    assert (tmp_path / "o" / "one_restored.png").is_file()
