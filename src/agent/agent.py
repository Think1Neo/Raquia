"""
agent.py — CLI del Agente de Programación Personal.

Arranca un REPL interactivo que usa el orquestador planner→executor→evaluador.
Las tools reales (rag_search, memory_search, etc.) se importan desde los
módulos del servidor MCP (rag.py, memory.py, tasks.py...).
Si no están disponibles, carga stubs para desarrollo/prueba.

Uso:
    python agent.py
    python agent.py --persona senior
    python agent.py --quiet
    python agent.py --user mi_usuario
"""

import argparse
import os
import sys
import time

SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

# stdout está reservado para MCP; todos nuestros prints van a stderr
# PERO en modo CLI somos el proceso principal, así que usamos stdout normal.
# Para coexistir con MCP, lanzar agent.py en un proceso separado.

def _setup_args():
    p = argparse.ArgumentParser(description="Agente de Programación Personal")
    p.add_argument("--persona", default=None,
                   help="Personalidad: default|senior|socratic|hacker|mentor")
    p.add_argument("--user",    default=None,
                   help="user_id para cargar perfil desde BD (requiere DB activa)")
    p.add_argument("--quiet",   action="store_true",
                   help="Modo silencioso (sin logs visuales)")
    p.add_argument("--no-db",   action="store_true",
                   help="Forzar stubs aunque haya BD disponible")
    return p.parse_args()


# ── Carga de tools ───────────────────────────────────────────────────────────

def _cargar_tools(user_id: str, no_db: bool = False) -> dict:
    """
    Carga el registry de tools.
    Si no_db=True o falla la importación, devuelve stubs para desarrollo.
    """
    if no_db:
        return _tools_stub(user_id)

    try:
        from tools.registry import build_registry
        registry = build_registry(user_id=user_id)
        print("[agent] ✓ Tools cargadas desde tools.registry.", file=sys.stderr)
        return registry
    except ImportError as e:
        print(f"[agent] ⚠  tools.registry no disponible ({e}). Usando stubs.", file=sys.stderr)
        return _tools_stub(user_id)


def _tools_stub(user_id: str = "default") -> dict:
    """Stubs para desarrollo sin BD/Ollama activo."""
    print("[agent] 🔧 Modo stub — tools simuladas.", file=sys.stderr)

    def _stub_rag(query: str, **_):
        return [{"titulo": "STUB", "contenido": f"(sin BD) Búsqueda simulada: {query}", "score": 0.0}]

    def _stub_mem(query: str, **_):
        return [{"hecho": f"(sin BD) Memoria simulada: {query}", "tipo": "hecho"}]

    def _stub_code(query: str, **_):
        return [{"symbol_name": "STUB", "contenido": f"(sin BD) Código simulado: {query}", "score": 0.0}]

    def _stub_save(hecho: str, **_):
        return f"(stub) Hecho guardado: {hecho}"

    def _stub_recuerdo(contenido: str, **_):
        return f"(stub) Recuerdo guardado: {contenido}"

    def _stub_list(**_):
        return [{"id": 1, "titulo": "Tarea de prueba", "estado": "pendiente", "prioridad": 3}]

    def _stub_create(titulo: str, **_):
        return f"(stub) Tarea creada: {titulo}"

    def _stub_update(tarea_id: int, **_):
        return f"(stub) Tarea {tarea_id} actualizada"

    def _stub_ingest(path: str, **_):
        return f"(stub) Ingesta simulada: {path}"

    return {
        "rag_search":      _stub_rag,
        "code_search":     _stub_code,
        "memory_search":   _stub_mem,
        "save_memory":     _stub_save,
        "save_recuerdo":   _stub_recuerdo,
        "list_tasks":      _stub_list,
        "create_task":     _stub_create,
        "update_task":     _stub_update,
        "ingest_code":     _stub_ingest,
        "ingest_document": _stub_ingest,
    }


# ── Carga de perfil ──────────────────────────────────────────────────────────

def _cargar_perfil(user_id: str | None, persona_override: str | None) -> dict:
    """Intenta leer perfil_usuario de la BD; fallback a dict básico."""
    perfil_base = {
        "user_id":             user_id or "default",
        "nombre":              None,
        "idioma":              "es",
        "profesion":           None,
        "personalidad_agente": persona_override,
        "preferencias":        {},
    }

    if not user_id:
        return perfil_base

    try:
        import asyncio
        import asyncpg
        from config import DB_URL

        async def _fetch():
            conn = await asyncpg.connect(DB_URL)
            row  = await conn.fetchrow(
                "SELECT * FROM perfil_usuario WHERE user_id=$1", user_id
            )
            await conn.close()
            return dict(row) if row else None

        row = asyncio.run(_fetch())
        if row:
            if persona_override:
                row["personalidad_agente"] = persona_override
            print(f"[agent] ✓ Perfil cargado: {row.get('nombre') or user_id}", file=sys.stderr)
            return row
        else:
            print(f"[agent] ⚠  user_id '{user_id}' no encontrado en BD, usando defaults.", file=sys.stderr)
    except Exception as e:
        print(f"[agent] ⚠  No se pudo cargar perfil ({e}).", file=sys.stderr)

    return perfil_base


# ── REPL ─────────────────────────────────────────────────────────────────────

_BANNER = """
╔══════════════════════════════════════════════════════════╗
║   🤖  Agente de Programación Personal  v1.0              ║
║   Escribe tu consulta. Comandos especiales:              ║
║     /limpiar   — borra historial de sesión               ║
║     /persona X — cambia personalidad en caliente         ║
║     /persona?  — lista personalidades disponibles        ║
║     /plan      — muestra el último plan generado         ║
║     /salir     — cierra el agente                        ║
╚══════════════════════════════════════════════════════════╝
"""

def run_repl(args):
    # Configurar LOG_LEVEL si --quiet
    if args.quiet:
        os.environ["AGENT_LOG_LEVEL"] = "quiet"

    # Importaciones tardías (respetan el env var LOG_LEVEL)
    import logs as L
    from orchestrator import Orchestrator
    from personality  import list_personas

    tools   = _cargar_tools(user_id=args.user or "default", no_db=args.no_db)
    perfil  = _cargar_perfil(args.user, args.persona)

    orch = Orchestrator(perfil=perfil, tools_registry=tools)

    print(_BANNER, file=sys.stderr)

    persona_actual = perfil.get("personalidad_agente") or "default"
    ultimo_plan: list[dict] = []

    while True:
        try:
            query = input(f"\n[{persona_actual}] › ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n[agent] Hasta luego.", file=sys.stderr)
            break

        if not query:
            continue

        # ── Comandos especiales ──────────────────────────────────────────
        if query == "/salir":
            print("[agent] Hasta luego.", file=sys.stderr)
            break

        if query == "/limpiar":
            orch.limpiar_historial()
            print("✓ Historial limpiado.", file=sys.stderr)
            continue

        if query == "/persona?":
            print("Personalidades: " + ", ".join(list_personas()), file=sys.stderr)
            continue

        if query.startswith("/persona "):
            nueva = query.split(" ", 1)[1].strip()
            perfil["personalidad_agente"] = nueva
            orch.set_perfil(perfil)
            persona_actual = nueva
            print(f"✓ Personalidad → {nueva}", file=sys.stderr)
            continue

        if query == "/plan":
            if ultimo_plan:
                for i, p in enumerate(ultimo_plan, 1):
                    print(f"  {i}. {p}", file=sys.stderr)
            else:
                print("(ningún plan todavía)", file=sys.stderr)
            continue

        # ── Consulta normal ──────────────────────────────────────────────
        t0 = time.time()
        result = orch.run(query)
        elapsed = time.time() - t0

        if result.planes:
            ultimo_plan = result.planes[-1]

        # La respuesta va a stdout (puede ser redirigida / capturada)
        print()
        print(result.respuesta)
        print()

        if not args.quiet:
            print(
                f"[{elapsed:.1f}s | intentos={result.intentos} | "
                f"{'✓' if result.satisfecho else '⚠'}]",
                file=sys.stderr,
            )


# ── Entrypoint ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = _setup_args()
    run_repl(args)
