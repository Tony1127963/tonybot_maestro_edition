from pathlib import Path
import re, sys

p = Path("tonybot_maestro_edition.py")
src = p.read_text(encoding="utf-8")

changed = []

# 0) Všechny printy -> flush=True (jen kde ještě není)
src2 = re.sub(r"print\((?![^)]*flush=)([^)]*)\)", r"print(\1, flush=True)", src)
if src2 != src:
    changed.append("print(..., flush=True)")
    src = src2

# 1) Na startu vypsat config + seznam párů
if "▶️ instruments(" not in src:
    src = re.sub(
        r"(def\s+main\(\)\s*:\s*\n\s*ctrl\s*=\s*MaestroController[^\n]*\n\s*cfg\s*=\s*ctrl\.cfg\s*\n)",
        r"\1    print(f\"▶️ instruments({len(cfg.instruments)}): {', '.join(cfg.instruments)}\", flush=True)\n"
        r"    print(f\"▶️ tf={cfg.tf} poll={cfg.poll}s env={OANDA_ENV} _HAS_TRADECRCDO={_HAS_TRADECRCDO}\", flush=True)\n",
        src, count=1
    )
    changed.append("startup prints")

# 2) V loop() před next_decision(): „scanning …“
if "🔎 scanning {ins}" not in src:
    src = re.sub(
        r"(for\s+ins\s+in\s+self\.cfg\.instruments\s*:\s*\n)",
        r"\1            print(f\"🔎 scanning {ins}…\", flush=True)\n",
        src, count=1
    )
    changed.append("scanning print in loop()")

# 3) V loop() po next_decision(): souhrnný řádek pro každý pár
if "| score " not in src:
    src = re.sub(
        r"(dec,\s*df,\s*ind\s*=\s*self\.next_decision\(ins,\s*self\.cfg\.tf\)\s*\n)",
        r"\1"
        r"            action = dec.get('action', 'HOLD')\n"
        r"            dirn   = (dec.get('direction') or '')\n"
        r"            score  = float(dec.get('score', 0.0))\n"
        r"            need   = float(dec.get('min_needed', 0.0))\n"
        r"            if action == 'ENTRY':\n"
        r"                color = '\\x1b[92m' if dirn.upper() == 'LONG' else '\\x1b[91m'\n"
        r"            elif action == 'HOLD_OPEN':\n"
        r"                color = '\\x1b[94m'\n"
        r"            else:\n"
        r"                color = '\\x1b[90m'\n"
        r"            print(f\"{color}📈 {ins} {self.cfg.tf} | {action} {dirn} | score {score:.2f}/{need:.2f}\\x1b[0m\", flush=True)\n",
        src, count=1
    )
    changed.append("per-pair result print")

# 4) V next_decision() po načtení df: info o svíčkách
if "📦" not in src:
    src = re.sub(
        r"(\n\s*df\s*=\s*fetch_oanda_candles\([^\n]+\)\s*\n)",
        r"\1        print(f\"   📦 {instrument}: candles={len(df)} last={df.index[-1] if len(df) else '—'}\", flush=True)\n",
        src, count=1
    )
    changed.append("candles count print")

# 5) Heartbeat před sleepem (pokud ještě není)
if "⏳ další scan za" not in src:
    src = re.sub(
        r"(time\.sleep\(self\.cfg\.poll\))",
        r'print(f"⏳ další scan za {self.cfg.poll}s… (Ctrl+C pro ukončení)", flush=True)\n            \1',
        src, count=1
    )
    changed.append("heartbeat before sleep")

# Záloha + zápis
backup = p.with_suffix(".py.bak")
backup.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
p.write_text(src, encoding="utf-8")

print("Patche aplikovány:", ", ".join(changed) if changed else "nic nebylo potřeba")
print("Záloha:", backup)
