import numpy as np
import pytest

from bench import stats


def test_kappa_example_from_spec():
    assert stats.kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)


def test_kappa_perfect_and_constant():
    assert stats.kappa([1, 0, 1, 0], [1, 0, 1, 0]) == pytest.approx(1.0)
    assert np.isnan(stats.kappa([1, 1], [1, 1]))


def test_precision_recall_loop_class():
    p, r = stats.precision_recall([1, 1, 0, 0], [1, 0, 1, 0])
    assert p == pytest.approx(0.5) and r == pytest.approx(0.5)


def test_bootstrap_ci_contains_point_and_is_deterministic():
    rng = np.random.default_rng(0)
    h = rng.integers(0, 2, 300)
    j = np.where(rng.random(300) < 0.8, h, 1 - h)
    lo, hi = stats.bootstrap_ci(h, j, stats.kappa, n_boot=500, seed=1)
    k = stats.kappa(h, j)
    assert lo < k < hi
    assert (lo, hi) == stats.bootstrap_ci(h, j, stats.kappa, n_boot=500, seed=1)


def test_paired_diff_identical_judges_is_zero():
    h = np.array([1, 0] * 50)
    j = np.array([1, 0] * 25 + [0, 1] * 25)
    d, lo, hi, sd = stats.paired_kappa_diff(h, j, j, n_boot=200, seed=0)
    assert d == 0 and lo == 0 and hi == 0 and sd == 0


def test_ci_width_shrinks_with_n():
    rng = np.random.default_rng(0)
    h = rng.integers(0, 2, 300)
    j = np.where(rng.random(300) < 0.8, h, 1 - h)
    curve = stats.ci_width_curve(h, j, ns=[100, 1200], n_boot=400, seed=0)
    assert curve[1200] < curve[100]


def test_labels_needed_formula():
    # n * ((1.96 + 0.84) * sd / d) ** 2
    assert stats.labels_needed(n=300, sd_diff=0.05, d=0.10) == pytest.approx(300 * (2.8 * 0.05 / 0.10) ** 2)


def test_null_verdicts_are_counted_and_excluded():
    h = [1, 0, 1, 0]
    j = [1, None, 1, 0]
    m = stats.judge_metrics(h, j, n_boot=50, seed=0)
    assert m["n_null"] == 1 and m["n"] == 3 and m["kappa"] == pytest.approx(1.0)


def test_latency_percentiles():
    p50, p95 = stats.latency_percentiles([10, 20, 30, 40, 1000])
    assert p50 == 30 and p95 > 40


def test_krippendorff_alpha_two_coders_hand_computed():
    # coincidences: o11=2, o00=4, o01=o10=1; n=8, n1=3, n0=5 -> 1 - 7*2/(2*15)
    a = stats.krippendorff_alpha([[1, 1], [1, 0], [0, 0], [0, 0]])
    assert a == pytest.approx(1 - 14 / 30)


def test_krippendorff_alpha_handles_missing_and_perfect():
    assert stats.krippendorff_alpha([[1, 1, 1], [0, 0], [1, None, 1], [0, 0, 0]]) == pytest.approx(1.0)


def test_pabak_f1_balanced_accuracy():
    h, j = [1, 1, 0, 0], [1, 0, 0, 0]
    assert stats.pabak(h, j) == pytest.approx(0.5)
    assert stats.f1(h, j) == pytest.approx(2 * 1.0 * 0.5 / 1.5)
    assert stats.balanced_accuracy(h, j) == pytest.approx((0.5 + 1.0) / 2)


def test_kappa_at_prevalence():
    assert stats.kappa_at_prevalence(1.0, 1.0, 0.2) == pytest.approx(1.0)
    assert stats.kappa_at_prevalence(0.5, 0.5, 0.3) == pytest.approx(0.0)
    # the same judge looks worse on rarer loops
    assert stats.kappa_at_prevalence(0.9, 0.9, 0.1) < stats.kappa_at_prevalence(0.9, 0.9, 0.5)


def test_run_stability():
    h = [1, 0, 1, 0]
    runs = [[1, 0, 1, 0], [1, 0, 0, 0], [1, 0, 1, 0]]
    s = stats.run_stability(h, runs)
    assert s["n_runs"] == 3
    assert s["flip_rate"] == pytest.approx(0.25)
    assert s["majority"] == [1, 0, 1, 0]
    assert s["kappa_sd"] > 0


def test_gold_labels_final_then_majority_then_a(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("id,rater,loop,note\nx,A,1,\nx,B,0,\nx,C,0,\ny,A,1,\ny,B,0,\ny,final,0,\nz,A,1,\nz,B,0,\n")
    g = stats.adjudicated_labels(p)
    assert g == {"x": 0, "y": 0, "z": 1}
