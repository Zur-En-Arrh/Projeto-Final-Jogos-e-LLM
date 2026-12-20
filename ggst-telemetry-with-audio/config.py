"""Constantes, personagens, configuração (config.json) e utilitários compartilhados."""
from __future__ import annotations

import copy
import json
import os
import re
import sys
from pathlib import Path


def _app_dir() -> Path:
    # Pasta do .exe (PyInstaller) ou do script.
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


APP_DIR = _app_dir()
CONFIG_FILE = APP_DIR / "config.json"
ICON_DIR = APP_DIR / "icons"
DEFAULT_OUTPUT_DIR = APP_DIR / "data"

SAMPLE_HZ = 250
FRAME_RATE = 60
AXIS_THRESHOLD = 0.60
CONFIG_VERSION = 3
APP_VERSION = "2.0.0"

SLOTS = ["p1", "p2"]
SLOT_NAME = {"p1": "Player 1", "p2": "Player 2"}

DIRECTIONS = ["LEFT", "RIGHT", "UP", "DOWN"]
# Ordem de exibição dos botões (linha 1: P K S HS / linha 2: D RC FD DASH).
ACTIONS = [
    ("P", "Punch"), ("K", "Kick"), ("S", "Slash"), ("HS", "Heavy slash"),
    ("D", "Dust"), ("RC", "Roman cancel"), ("FD", "Faultless def."), ("DASH", "Dash"),
]
BUTTONS = [a for a, _ in ACTIONS]
# Ordem das colunas nos CSV (mesma do script original).
INPUTS = ["LEFT", "RIGHT", "UP", "DOWN", "P", "K", "S", "HS", "D", "DASH", "FD", "RC"]
MOVEMENTS = ["D-pad + stick", "D-pad only", "Stick only", "Custom"]

# (nome salvo nos metadados, nome exibido no card)
CHARACTERS = [
    ("Sol Badguy", "Sol Badguy"), ("Ky Kiske", "Ky Kiske"), ("May", "May"), ("Axl Low", "Axl Low"),
    ("Chipp Zanuff", "Chipp Zanuff"), ("Potemkin", "Potemkin"), ("Faust", "Faust"), ("Millia Rage", "Millia Rage"),
    ("Zato-1", "Zato-1"), ("Ramlethal Valentine", "Ramlethal"), ("Leo Whitefang", "Leo Whitefang"),
    ("Nagoriyuki", "Nagoriyuki"),
    ("Giovanna", "Giovanna"), ("Anji Mito", "Anji Mito"), ("I-No", "I-No"), ("Goldlewis Dickinson", "Goldlewis"),
    ("Jack-O'", "Jack-O'"), ("Happy Chaos", "Happy Chaos"), ("Baiken", "Baiken"), ("Testament", "Testament"),
    ("Bridget", "Bridget"), ("Sin Kiske", "Sin Kiske"), ("Bedman?", "Bedman?"), ("Asuka R♯", "Asuka R♯"),
    ("Johnny", "Johnny"), ("Elphelt Valentine", "Elphelt"), ("A.B.A", "A.B.A"), ("Slayer", "Slayer"),
    ("Queen Dizzy", "Queen Dizzy"), ("Venom", "Venom"), ("Unika", "Unika"), ("Lucy", "Lucy"),
    ("Jam Kuradoberi", "Jam Kuradoberi"), ("Robo-Ky", "Robo-Ky"),
]
CHAR_NAMES = [n for n, _ in CHARACTERS]
CHAR_DISPLAY = dict(CHARACTERS)

# Telemetria de vida (barras P1/P2): escolha feita ANTES da sessão.
HEALTH_MODES = [("import_later", "Import recording later"), ("screen", "Capture screen simultaneously")]
HEALTH_MODE_NAMES = [m for m, _ in HEALTH_MODES]
HEALTH_DEVICES = ["auto", "gpu", "cpu"]


def default_health() -> dict:
    return {
        "mode": "import_later",        # "import_later": nada roda na captura | "screen": captura de tela simultânea
        "mode_chosen": False,          # a escolha explícita já foi feita pelo usuário?
        "device": "auto",              # auto (GPU se houver CUDA) | gpu | cpu
        "model_path": "",              # "" = health_model/best.pt empacotado
        "config_path": "",             # "" = health_model/tracking.json empacotado (ROIs e preprocessamento)
        "monitor": 1,                  # monitor do MSS (1 = primário), usado quando não há região
        "region": None,                # [left, top, width, height] da área de jogo; None = monitor inteiro
        "fps": 30,                     # frequência de amostragem da tela (Hz)
        "import_fps": 30,              # frequência de análise ao importar um vídeo (Hz)
        "max_sample_age_ms": 200,      # idade máxima da amostra associada a uma linha de comandos
        "temporal": {},                # sobrescritas do filtro temporal (vazio = valores do tracking.json)
        "last_video_dir": "",
    }


XBOX_PROFILE = "Strive / Standard Xbox"
BLANK_PROFILE = "Strive / Blank"
# Índices do pygame 2 / SDL2 no Windows (XInput): A=0 B=1 X=2 Y=3 LB=4 RB=5 View=6 Menu=7 L3=8 R3=9.
# Gatilhos são eixos: LT=4, RT=5 (repouso em -1).
XBOX_MAPPING = {
    "P": {"type": "button", "index": 2}, "K": {"type": "button", "index": 0},
    "S": {"type": "button", "index": 3}, "HS": {"type": "button", "index": 1},
    "D": {"type": "button", "index": 5}, "RC": {"type": "axis", "index": 5, "direction": 1},
    "FD": {"type": "button", "index": 4}, "DASH": {"type": "axis", "index": 4, "direction": 1},
}
XBOX_BUTTON_NAMES = {0: "A", 1: "B", 2: "X", 3: "Y", 4: "LB", 5: "RB", 6: "VIEW", 7: "MENU", 8: "L3", 9: "R3"}
XBOX_AXIS_NAMES = {4: "LT", 5: "RT"}


def slug_first(name: str) -> str:
    """Primeiro nome simplificado, para nomes de arquivo de partida (sol, ky...)."""
    first = (name.split() or ["x"])[0]
    return re.sub(r"[^a-z0-9]", "", first.lower()) or "x"


def slug_file(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "x"


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def is_xbox(name: str) -> bool:
    n = (name or "").lower()
    # Inclui fightsticks XInput (ex.: Hori Real Arcade Pro), que usam os mesmos índices do Xbox.
    return any(t in n for t in ("xbox", "x-box", "xinput", "hori", "arcade", "fightstick", "fight stick"))


def binding_label(binding: dict | None, xbox: bool = False) -> str:
    if not binding:
        return "—"
    typ = binding.get("type")
    idx = int(binding.get("index", -1))
    if typ == "button":
        return XBOX_BUTTON_NAMES.get(idx, f"B{idx}") if xbox else f"B{idx}"
    if typ == "axis":
        d = int(binding.get("direction", 1))
        if xbox and d > 0 and idx in XBOX_AXIS_NAMES:
            return XBOX_AXIS_NAMES[idx]
        return f"AX{idx}{'+' if d > 0 else '-'}"
    if typ == "hat":
        x, y = binding.get("x", 0), binding.get("y", 0)
        arrows = {(0, 1): "↑", (0, -1): "↓", (-1, 0): "←", (1, 0): "→",
                  (-1, 1): "↖", (1, 1): "↗", (-1, -1): "↙", (1, -1): "↘"}
        return "D" + arrows.get((x, y), "?")
    return "?"


# --------------------------------------------------------------------------- #
# Perfis e configuração
# --------------------------------------------------------------------------- #
def builtin_profiles() -> dict:
    return {
        XBOX_PROFILE: {"movement": MOVEMENTS[0], "deadzone": 15, "mapping": copy.deepcopy(XBOX_MAPPING)},
        BLANK_PROFILE: {"movement": MOVEMENTS[0], "deadzone": 15, "mapping": {}},
    }


def all_profiles(config: dict) -> dict:
    profiles = builtin_profiles()
    for name, prof in config.get("profiles", {}).items():
        if isinstance(prof, dict) and name not in profiles:
            profiles[name] = prof
    return profiles


def apply_profile(player_cfg: dict, name: str, profile: dict) -> None:
    """Aplica um perfil NO LUGAR (mantém a referência do dicionário do jogador)."""
    player_cfg["mapping"] = copy.deepcopy(profile.get("mapping", {}))
    player_cfg["movement"] = profile.get("movement", MOVEMENTS[0])
    player_cfg["deadzone"] = int(profile.get("deadzone", 15))
    player_cfg["profile"] = name


def default_profile_name(controller_name: str) -> str:
    return XBOX_PROFILE if is_xbox(controller_name) else BLANK_PROFILE


def _player_default() -> dict:
    return {"controller_name": "", "controller_guid": "", "profile": "",
            "movement": MOVEMENTS[0], "deadzone": 15, "mapping": {}}


def default_config() -> dict:
    return {
        "version": CONFIG_VERSION,
        "players": {s: _player_default() for s in SLOTS},
        "profiles": {},
        "split": {"key_name": "F8", "vk": 0x77, "qt_key": 0x01000037,
                  "combo": [8, 9], "hold_ms": 500, "background": True},
        "output_dir": str(DEFAULT_OUTPUT_DIR),
        "characters": {"p1": "Sol Badguy", "p2": "Ky Kiske"},
        "ui_scale": None,
        "first_run_done": False,
        # Separação de rounds pelo áudio do jogo (loopback do Windows). device "" = saída padrão.
        "audio": {"enabled": False, "device": ""},
        "health": default_health(),
        # Ajustes avançados do SDL (só mexa se o controle não for reconhecido).
        # sdl_video_driver: "" (padrão do sistema) | "dummy" | "windows"
        # sdl_hints: ex. {"SDL_JOYSTICK_HIDAPI": "0", "SDL_XINPUT_ENABLED": "0"}
        "advanced": {"sdl_video_driver": "", "sdl_hints": {}},
    }


def load_config() -> dict:
    cfg = default_config()
    data = None
    if CONFIG_FILE.exists():
        try:
            data = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = None
    if not isinstance(data, dict):
        return cfg

    migrated = False
    players = data.get("players")
    if isinstance(players, dict):
        for slot in SLOTS:
            src = players.get(slot)
            if not isinstance(src, dict):
                continue
            p = cfg["players"][slot]
            for key in ("controller_name", "controller_guid", "profile", "movement", "deadzone"):
                if key in src:
                    p[key] = src[key]
            if isinstance(src.get("mapping"), dict):
                p["mapping"] = {k: v for k, v in src["mapping"].items() if k in INPUTS and isinstance(v, dict)}
        migrated = int(data.get("version", 2)) < CONFIG_VERSION
    elif any(n in data for n in INPUTS):
        # Formato v1 (mapeamento plano de um jogador): vira o Player 1.
        cfg["players"]["p1"]["mapping"] = {k: v for k, v in data.items() if k in INPUTS and isinstance(v, dict)}
        migrated = True

    if migrated:
        # Mapeamentos antigos aprendiam as 4 direções: preserva usando o modo Custom.
        for slot in SLOTS:
            p = cfg["players"][slot]
            if all(d in p["mapping"] for d in DIRECTIONS):
                p["movement"] = "Custom"

    for slot in SLOTS:
        p = cfg["players"][slot]
        if p["movement"] not in MOVEMENTS:
            p["movement"] = MOVEMENTS[0]
        try:
            p["deadzone"] = max(0, min(60, int(p["deadzone"])))
        except (TypeError, ValueError):
            p["deadzone"] = 15

    if isinstance(data.get("profiles"), dict):
        cfg["profiles"] = data["profiles"]
    if isinstance(data.get("split"), dict):
        cfg["split"].update({k: v for k, v in data["split"].items() if k in cfg["split"]})
    if isinstance(data.get("output_dir"), str) and data["output_dir"]:
        cfg["output_dir"] = data["output_dir"]
    chars = data.get("characters")
    if isinstance(chars, dict):
        for slot in SLOTS:
            if chars.get(slot) in CHAR_NAMES:
                cfg["characters"][slot] = chars[slot]
    if isinstance(data.get("first_run_done"), bool):
        cfg["first_run_done"] = data["first_run_done"]
    adv = data.get("advanced")
    if isinstance(adv, dict):
        if isinstance(adv.get("sdl_video_driver"), str):
            cfg["advanced"]["sdl_video_driver"] = adv["sdl_video_driver"]
        if isinstance(adv.get("sdl_hints"), dict):
            cfg["advanced"]["sdl_hints"] = {str(k): str(v) for k, v in adv["sdl_hints"].items()}
    au = data.get("audio")
    if isinstance(au, dict):
        if isinstance(au.get("enabled"), bool):
            cfg["audio"]["enabled"] = au["enabled"]
        if isinstance(au.get("device"), str):
            cfg["audio"]["device"] = au["device"]
    he = data.get("health")
    if isinstance(he, dict):
        h = cfg["health"]
        if he.get("mode") in HEALTH_MODE_NAMES:
            h["mode"] = he["mode"]
        if isinstance(he.get("mode_chosen"), bool):
            h["mode_chosen"] = he["mode_chosen"]
        if he.get("device") in HEALTH_DEVICES:
            h["device"] = he["device"]
        for key in ("model_path", "config_path", "last_video_dir"):
            if isinstance(he.get(key), str):
                h[key] = he[key]
        for key, lo, hi in (("monitor", 1, 16), ("fps", 1, 240), ("import_fps", 1, 240),
                            ("max_sample_age_ms", 20, 5000)):
            if isinstance(he.get(key), (int, float)) and not isinstance(he.get(key), bool) and lo <= he[key] <= hi:
                h[key] = he[key]
        reg = he.get("region")
        if (isinstance(reg, list) and len(reg) == 4
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in reg)):
            h["region"] = [int(v) for v in reg]
        if isinstance(he.get("temporal"), dict):
            h["temporal"] = {str(k): v for k, v in he["temporal"].items()
                             if isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0}
    scale = data.get("ui_scale")
    if isinstance(scale, (int, float)) and 0.3 <= scale <= 2.0:
        cfg["ui_scale"] = float(scale)
    return cfg


def save_config(config: dict) -> None:
    tmp = CONFIG_FILE.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, CONFIG_FILE)
    except OSError:
        pass
