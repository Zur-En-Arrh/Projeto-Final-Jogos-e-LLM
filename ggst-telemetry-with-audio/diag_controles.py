"""Diagnostico: por que um controle nao aparece no Strive Input Logger.

Uso (dentro do venv, com o controle conectado e o app FECHADO):
    python diag_controles.py

Gera tambem diag_controles.txt ao lado do script, para voce me enviar.
"""
import io
import os
import subprocess
import sys
import json

OUT = io.StringIO()


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    OUT.write(s + "\n")


def windows_devices():
    """Lista o que o Windows enxerga (independe do pygame)."""
    ps = (
        "Get-PnpDevice -PresentOnly | Where-Object { $_.Class -in "
        "'HIDClass','USB','XboxComposite','Xbox360Peripherals','MEDIA' -or "
        "$_.FriendlyName -match 'game|joystick|controller|controle|stick|arcade|haute|board' } | "
        "Select-Object Status,Class,FriendlyName,InstanceId | Format-List"
    )
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, timeout=60)
        p(r.stdout.strip() or "(sem saida)")
        if r.stderr.strip():
            p("stderr:", r.stderr.strip())
    except Exception as exc:
        p("falha ao consultar o Windows:", exc)


def pygame_pass(label, env):
    """Roda o pygame em um processo limpo com as variaveis de ambiente dadas."""
    code = r"""
import os, json
import pygame
pygame.display.init(); pygame.joystick.init()
out = []
for i in range(pygame.joystick.get_count()):
    j = pygame.joystick.Joystick(i)
    try: g = j.get_guid()
    except Exception: g = "?"
    out.append(dict(i=i, name=j.get_name(), guid=g, buttons=j.get_numbuttons(),
                    axes=j.get_numaxes(), hats=j.get_numhats()))
print(json.dumps(dict(sdl=".".join(map(str, pygame.version.SDL)), pygame=pygame.version.ver, joys=out)))
"""
    e = dict(os.environ)
    e.update(env)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=e, timeout=60)
    p(f"\n[{label}] {env or '(padrao do app)'}")
    if r.returncode != 0:
        p("erro:", r.stderr.strip()[-400:])
        return
    last = r.stdout.strip().splitlines()[-1]
    d = json.loads(last)
    p(f"pygame {d['pygame']} SDL {d['sdl']} | controles vistos: {len(d['joys'])}")
    for j in d["joys"]:
        p(f"  #{j['i']} {j['name']!r} guid={j['guid']} botoes={j['buttons']} eixos={j['axes']} hats={j['hats']}")


def main():
    p("=== 1) O que o Windows enxerga ===")
    windows_devices()
    p("\n=== 2) O que o pygame/SDL enxerga, em varias configuracoes ===")
    base = {"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS": "1", "SDL_JOYSTICK_WGI": "0"}
    pygame_pass("config atual do app", base)
    pygame_pass("HIDAPI desligado", {**base, "SDL_JOYSTICK_HIDAPI": "0"})
    pygame_pass("HIDAPI ligado", {**base, "SDL_JOYSTICK_HIDAPI": "1"})
    pygame_pass("WGI ligado", {**base, "SDL_JOYSTICK_WGI": "1"})
    pygame_pass("RAWINPUT desligado", {**base, "SDL_JOYSTICK_RAWINPUT": "0"})
    pygame_pass("XInput desligado", {**base, "SDL_XINPUT_ENABLED": "0"})
    pygame_pass("tudo padrao do SDL", {"SDL_JOYSTICK_WGI": "1"})
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diag_controles.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(OUT.getvalue())
    print(f"\nSalvo em {path}")


if __name__ == "__main__":
    main()
