## Agente personal

Un pequeño agente que realice para acompañarme en la vida. Hoy en dia se estan haciedo populares los agentes, ademas que son caros, por lo que me di en la tarea de crear el mio propio aunque es limitado ayuda.

> *Tambien sirve cuando estas solito.*

> [!IMPORTANT]
> Revisa la documentacion si quieres entender todo lo demas 

### REQUERIMIENTOS

- Primero nesecitas una gpu de nvidia, desgraciadamente correr llms de manera local es muy exigente computacionalmente.

- Tener docker instalado en tu sistema.

- python 3.12.12 (Recomiendo tener ya sea uv o conda para hacer un entorno).

- ollama.

- **Linux**
### Uso

Desde la raiz del proyecto:

```bash
pip install -r requirements.txt
PYTHONPATH=src python src/agent/agent.py --user default
```

Servidor MCP dinamico:

```bash
PYTHONPATH=src python src/tools/mcp_server.py
```

Las tools se registran en `src/tools/registry.py`. Ese archivo es la fuente de
verdad para el CLI, el planner y el servidor MCP. Para agregar una tool nueva,
crea su funcion y agrega un `ToolSpec`; el MCP la publica automaticamente.

Tools principales:

- `rag_search`: busca en documentos indexados.
- `code_search`: busca en codigo indexado.
- `memory_search`, `save_memory`, `save_recuerdo`: memoria del usuario.
- `list_tasks`, `create_task`, `update_task`: backlog personal.
- `ingest_document`, `ingest_code`: ingesta para alimentar el RAG.

Flujo agentico actual:

```text
consulta -> planner -> executor -> evaluator -> replan si hace falta -> respuesta
```

Regla de ahorro:

- El primer nodo siempre es el `planner`.
- `rag_search`, `memory_search` y `code_search` son tools bajo demanda.
- No se precarga RAG ni memoria en cada consulta.
- El agente solo consulta una tool cuando el planner determina que hace falta
  estado real del proyecto, documentos propios, memoria del usuario o codigo
  indexado.


