# -*- mode: python ; coding: utf-8 -*-
import glob
import importlib.util
import os

from PyInstaller.utils.hooks import collect_all, collect_data_files

datas = [('audio_refs', 'audio_refs'), ('health_model', 'health_model')]
datas += collect_data_files('ultralytics')
binaries = []
# Telemetria de vida: o ultralytics precisa da extensao nativa do torchvision (_C.pyd, _C_stable.pyd, .so ...).
# O nome muda entre versoes e o hook padrao so conhece 'torchvision._C'; sem ela o executavel falha com
# "operator torchvision::nms does not exist". Por isso todas as extensoes da pasta do pacote sao incluidas.
_tv = importlib.util.find_spec('torchvision')
if _tv is not None and _tv.submodule_search_locations:
    for _dir in _tv.submodule_search_locations:
        for _pat in ('*.pyd', '*.so', '*.dll'):
            binaries += [(_f, 'torchvision') for _f in glob.glob(os.path.join(_dir, _pat))]
hiddenimports = []
tmp_ret = collect_all('pocketsphinx')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]
tmp_ret = collect_all('pyaudiowpatch')
datas += tmp_ret[0]; binaries += tmp_ret[1]; hiddenimports += tmp_ret[2]


a = Analysis(
    ['app.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='StriveInputLogger',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='StriveInputLogger',
)
