import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform == "win32":
    # O motor dorme 1 ms por volta (pygame.time.wait). Sem pedir resolução de 1 ms ao Windows, cada volta leva
    # ~15,6 ms e a captura cai para ~64 Hz. Dentro do aplicativo o laço de eventos do Qt (timer de 16 ms) já pede
    # essa resolução; nos testes não há laço do Qt, então ela é pedida aqui.
    import ctypes
    ctypes.windll.winmm.timeBeginPeriod(1)

import pytest


@pytest.fixture(scope="session", autouse=True)
def qt_app():
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:                 # testes de lógica pura rodam sem Qt
        yield None
        return
    app = QApplication.instance() or QApplication([])
    yield app
