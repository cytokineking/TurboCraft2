"""Exercise preset discovery from a site directory outside the checkout."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tomllib


def test_installed_presets_are_independent_of_working_directory(tmp_path):
    root = Path(__file__).resolve().parents[1]
    prefix = tmp_path / "prefix"
    site = tmp_path / "site"
    shutil.copytree(root / "bindcraft", site / "bindcraft",
                    ignore=shutil.ignore_patterns("__pycache__", "weights"))
    # Stage data-files declared in pyproject.toml under prefix/share/turbocraft2/
    # and verify top-level settings/ and scaffolds/ are never installed into site/.
    packaging = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert not any(p.startswith(("settings", "scaffolds")) for p in packaging["packages"]["find"]["include"])
    for target_rel, patterns in packaging["data-files"].items():
        if not target_rel.startswith(("share/turbocraft2/settings", "share/turbocraft2/scaffolds")):
            continue
        for pattern in patterns:
            for source in root.glob(pattern):
                dest = prefix / target_rel / source.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
    assert not (site / "settings").exists()
    assert not (site / "scaffolds").exists()

    (tmp_path / "request.json").write_text("{}")
    check = f"""
import sys
from pathlib import Path
sys.prefix = {str(prefix)!r}
from bindcraft import cli, settings

assert Path(cli.__file__).parent == Path.cwd() / "site" / "bindcraft"
paths, overrides = cli.split_campaign_presets(["request.json", "--core", "benchmark"])
resolved = cli._resolve_cli_settings(paths[0], overrides)
profile, = settings.core_profile_layers({{"core": "benchmark"}})
assert profile and all(resolved[k] == v for k, v in profile.items())
assert settings.CORE_DEFAULTS["filters"]
for tier in ("target", "modality", "property"):
    names = settings.shipped_preset_names(tier)
    assert names
    for name in names:
        preset = settings.read_preset(tier, name)
        if preset.get("binder_scaffold"):
            assert Path(preset["binder_scaffold"]).is_file()
        for target in preset.get("targets", []):
            assert Path(target["target_path"]).is_file()
"""
    subprocess.run([sys.executable, "-c", check], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(site)), check=True)


def _stage_data_files(root: Path, dest_base: Path) -> None:
    packaging = tomllib.loads((root / "pyproject.toml").read_text())["tool"]["setuptools"]
    for target_rel, patterns in packaging["data-files"].items():
        if not target_rel.startswith(("share/turbocraft2/settings", "share/turbocraft2/scaffolds")):
            continue
        for pattern in patterns:
            for source in root.glob(pattern):
                dest = dest_base / target_rel / source.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)


def test_bundled_dir_ignores_unrelated_settings_and_handles_wheel_unpack_and_user_base(tmp_path):
    root = Path(__file__).resolve().parents[1]
    # 1. Isolated wheel unpack with an unrelated colliding site/settings/ directory.
    site_dir = tmp_path / "wheel_unpack"
    shutil.copytree(root / "bindcraft", site_dir / "bindcraft",
                    ignore=shutil.ignore_patterns("__pycache__", "weights"))
    (site_dir / "settings").mkdir()
    (site_dir / "settings" / "unrelated.json").write_text("{}")
    _stage_data_files(root, site_dir / "turbocraft2-2.0.0.data" / "data")
    check_wheel = f"""
import site, sys, sysconfig
from pathlib import Path
sys.prefix = {str(tmp_path / 'empty_prefix')!r}
sysconfig.get_path = lambda name, *a, **kw: {str(tmp_path / 'empty_data')!r}
site.getuserbase = lambda: {str(tmp_path / 'empty_user')!r}
from bindcraft._engine import bundled_dir
s = bundled_dir("settings")
assert s == Path({str(site_dir / 'turbocraft2-2.0.0.data' / 'data' / 'share' / 'turbocraft2' / 'settings')!r}), s
assert (s / "core" / "default.json").is_file()
assert any(bundled_dir("scaffolds").glob("*.cif"))
"""
    subprocess.run([sys.executable, "-c", check_wheel], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(site_dir)), check=True)

    # 2. pip --user / sysconfig data-path fallback (without sibling .data/ dir).
    user_site = tmp_path / "user_site"
    shutil.copytree(root / "bindcraft", user_site / "bindcraft",
                    ignore=shutil.ignore_patterns("__pycache__", "weights"))
    user_base = tmp_path / "user_base"
    _stage_data_files(root, user_base)
    check_user = f"""
import site, sys, sysconfig
from pathlib import Path
sys.prefix = {str(tmp_path / 'empty_prefix')!r}
sysconfig.get_path = lambda name, *a, **kw: {str(tmp_path / 'empty_data')!r}
site.getuserbase = lambda: {str(user_base)!r}
from bindcraft._engine import bundled_dir
assert bundled_dir("settings") == Path({str(user_base / 'share' / 'turbocraft2' / 'settings')!r})
assert bundled_dir("scaffolds") == Path({str(user_base / 'share' / 'turbocraft2' / 'scaffolds')!r})
"""
    subprocess.run([sys.executable, "-c", check_user], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(user_site)), check=True)

    sysconfig_base = tmp_path / "sysconfig_data"
    _stage_data_files(root, sysconfig_base)
    check_syscfg = f"""
import site, sys, sysconfig
from pathlib import Path
sys.prefix = {str(tmp_path / 'empty_prefix')!r}
sysconfig.get_path = lambda name, *a, **kw: {str(sysconfig_base)!r}
site.getuserbase = lambda: {str(tmp_path / 'empty_user')!r}
from bindcraft._engine import bundled_dir
assert bundled_dir("settings") == Path({str(sysconfig_base / 'share' / 'turbocraft2' / 'settings')!r})
"""
    subprocess.run([sys.executable, "-c", check_syscfg], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(user_site)), check=True)
