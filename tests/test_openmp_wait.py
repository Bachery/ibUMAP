"""OpenMP wait policy set by ``import ibumap`` for OpenMP builds of pyFFTW."""

from importlib.machinery import ModuleSpec
import os
from pathlib import Path
import re
import subprocess
import sys
import textwrap

import pytest

import ibumap
from ibumap import _openmp_wait as omp

BUNDLED = "libgomp-e985bcbb.so.1.0.0"
SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def fake_runtime(monkeypatch, tmp_path):
    """A fake pyFFTW install and /proc/self/maps; restores the real import-time status."""
    saved_status = omp._STATUS
    package = tmp_path / "site" / "pyfftw"
    package.mkdir(parents=True)
    libs = tmp_path / "site" / "pyfftw.libs"
    libs.mkdir()
    maps = tmp_path / "maps"
    maps.write_text("")

    spec = ModuleSpec("pyfftw", None, is_package=True)
    spec.submodule_search_locations = [str(package)]
    monkeypatch.setattr(omp.importlib.util, "find_spec", lambda name: spec if name == "pyfftw" else None)
    monkeypatch.setattr(omp, "_PROC_MAPS", maps)
    monkeypatch.delitem(sys.modules, "pyfftw", raising=False)
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    omp._reset_for_tests()

    class Runtime:
        def bundle(self, name=BUNDLED):
            (libs / name).write_text("")

        def load(self, *names):
            maps.write_text(
                "".join(
                    f"7f00-7f01 r-xp 00000000 00:00 1 /opt/env/lib/{name}\n" for name in names
                )
            )

    yield Runtime()
    omp._STATUS = saved_status


def test_not_an_openmp_build_changes_nothing(fake_runtime):
    status = omp.prefer_passive_openmp_wait()
    assert status["action"] == "not_openmp_build"
    assert "OMP_WAIT_POLICY" not in os.environ
    assert status["expected_bundled_passive"] is None
    assert omp.bundled_openmp_fftw_passive()


def test_sets_passive_before_any_runtime_is_loaded(fake_runtime):
    fake_runtime.bundle()
    status = omp.prefer_passive_openmp_wait()
    assert status["action"] == "set_passive"
    assert os.environ["OMP_WAIT_POLICY"] == "PASSIVE"
    assert status["expected_bundled_passive"] is True
    assert status["expected_env_libgomp_passive"] is True
    assert omp.bundled_openmp_fftw_passive()


def test_bundled_runtime_loaded_first_is_too_late(fake_runtime):
    # e.g. a PyPI scikit-learn wheel bundles the same libgomp file name.
    fake_runtime.bundle()
    fake_runtime.load(BUNDLED)
    status = omp.prefer_passive_openmp_wait()
    assert status["action"] == "set_passive"
    assert status["libgomp_loaded_before"] == [BUNDLED]
    assert status["expected_bundled_passive"] is False
    assert status["expected_env_libgomp_passive"] is True
    assert not omp.bundled_openmp_fftw_passive()


def test_pyfftw_imported_first_is_too_late(fake_runtime, monkeypatch):
    fake_runtime.bundle()
    monkeypatch.setitem(sys.modules, "pyfftw", object())
    assert omp.prefer_passive_openmp_wait()["expected_bundled_passive"] is False


def test_environment_runtime_loaded_first_only_affects_itself(fake_runtime):
    # e.g. Numba's OpenMP threading layer has already started.
    fake_runtime.bundle()
    fake_runtime.load("libgomp.so.1")
    status = omp.prefer_passive_openmp_wait()
    assert status["expected_bundled_passive"] is True
    assert status["expected_env_libgomp_passive"] is False


@pytest.mark.parametrize(("value", "passive"), [("ACTIVE", False), ("passive", True), ("", False)])
def test_a_user_value_is_kept(fake_runtime, monkeypatch, value, passive):
    fake_runtime.bundle()
    fake_runtime.load(BUNDLED, "libgomp.so.1")
    monkeypatch.setenv("OMP_WAIT_POLICY", value)
    status = omp.prefer_passive_openmp_wait()
    assert status["action"] == "respect_user"
    assert os.environ["OMP_WAIT_POLICY"] == value
    assert status["expected_bundled_passive"] is passive
    assert status["expected_env_libgomp_passive"] is passive


def test_unknown_loaded_state_is_reported(fake_runtime, monkeypatch, tmp_path):
    fake_runtime.bundle()
    monkeypatch.setattr(omp, "_PROC_MAPS", tmp_path / "missing")
    status = omp.prefer_passive_openmp_wait()
    assert status["unknown_loaded_state"] is True
    assert status["libgomp_loaded_before"] is None


def test_status_is_computed_once_and_copied(fake_runtime):
    fake_runtime.bundle()
    first = omp.prefer_passive_openmp_wait()
    first["action"] = "changed"
    fake_runtime.load(BUNDLED)
    assert omp.get_openmp_wait_status()["action"] == "set_passive"
    assert omp.get_openmp_wait_status()["expected_bundled_passive"] is True


def test_public_status_matches_this_process():
    status = ibumap.get_openmp_wait_status()
    assert status["action"] in {"set_passive", "respect_user", "not_openmp_build"}
    if status["action"] == "set_passive":
        assert os.environ.get("OMP_WAIT_POLICY") == "PASSIVE"


# ---------------------------------------------------------------------------
# Real OpenMP runtimes, observed through OMP_DISPLAY_ENV in a fresh process.
# ---------------------------------------------------------------------------

_openmp_wheel = sys.platform == "linux" and bool(omp.pyfftw_bundled_libgomp())


def _run(pre_import: str, *, wait_policy=None):
    code = textwrap.dedent(
        f"""
        import json, sys, warnings
        sys.path.insert(0, {str(SRC)!r})
        {pre_import}
        import ibumap
        import pyfftw
        from ibumap.runtime.cpu_fft_threads import resolve_cpu_fft_threads
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            choice = resolve_cpu_fft_threads()
        status = ibumap.get_openmp_wait_status()
        print("RESULT" + json.dumps({{
            "expected": status["expected_bundled_passive"],
            "action": status["action"],
            "threads": choice.threads,
            "source": choice.source,
            "warnings": [str(w.message) for w in caught],
        }}))
        """
    )
    env = {k: v for k, v in os.environ.items() if k not in {"OMP_WAIT_POLICY", "IBUMAP_FFT_THREADS"}}
    env["OMP_DISPLAY_ENV"] = "VERBOSE"
    if wait_policy is not None:
        env["OMP_WAIT_POLICY"] = wait_policy
    done = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300, check=True
    )
    import json

    result = json.loads(done.stdout.split("RESULT", 1)[1])
    spin_counts = re.findall(r"GOMP_SPINCOUNT = '(\d+)'", done.stderr)
    return result, spin_counts


@pytest.mark.skipif(not _openmp_wheel, reason="needs Linux and the OpenMP pyFFTW wheel")
def test_importing_ibumap_first_makes_the_bundled_runtime_passive():
    result, spin_counts = _run("pass")
    assert result["action"] == "set_passive"
    assert result["expected"] is True
    # Every libgomp loaded after ibumap (bundled, or a conda scikit-learn's)
    # reports spin count 0, i.e. passive.
    assert spin_counts and set(spin_counts) == {"0"}
    assert result["source"] == "default"
    assert result["warnings"] == []


@pytest.mark.skipif(not _openmp_wheel, reason="needs Linux and the OpenMP pyFFTW wheel")
def test_importing_pyfftw_first_falls_back_to_one_fftw_thread():
    result, spin_counts = _run("import pyfftw")
    assert result["expected"] is False
    # The bundled runtime is loaded first, with the default spin count. Another
    # libgomp (e.g. conda scikit-learn's) may load later and is passive.
    assert spin_counts and spin_counts[0] == "300000"
    assert set(spin_counts[1:]) <= {"0"}
    assert (result["threads"], result["source"]) == (1, "openmp_fallback")
    assert len(result["warnings"]) == 1 and "OpenMP build of FFTW" in result["warnings"][0]


@pytest.mark.skipif(not _openmp_wheel, reason="needs Linux and the OpenMP pyFFTW wheel")
def test_a_user_active_policy_is_kept_and_falls_back():
    result, spin_counts = _run("pass", wait_policy="ACTIVE")
    assert result["action"] == "respect_user"
    assert result["expected"] is False
    assert spin_counts and set(spin_counts) == {"30000000000"}
    assert (result["threads"], result["source"]) == (1, "openmp_fallback")
