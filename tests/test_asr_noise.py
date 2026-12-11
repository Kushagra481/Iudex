import random

from bench.asr_noise import LEVELS, corrupt


def test_none_is_identity():
    assert corrupt("Haan theek hai, kal call karo", random.Random(1), "none") == "Haan theek hai, kal call karo"


def test_deterministic_per_seed():
    t = "Mera pincode 560034 hai aur main shaam ko ghar pe rehta hoon"
    assert corrupt(t, random.Random(3), "heavy") == corrupt(t, random.Random(3), "heavy")


def test_heavy_changes_more_than_light():
    t = " ".join(["haan theek hai main kal subah free hoon nahi toh shaam ko call karo"] * 20)
    from collections import Counter

    def changed(lvl):
        a, b = Counter(t.split()), Counter(corrupt(t, random.Random(0), lvl).split())
        return sum(((a - b) + (b - a)).values())

    assert 0 < changed("light") < changed("heavy")


def test_never_empty():
    for s in range(50):
        assert corrupt("haan", random.Random(s), "heavy").strip()


def test_levels():
    assert set(LEVELS) == {"none", "light", "heavy"}
