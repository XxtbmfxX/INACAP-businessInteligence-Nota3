# Plan de Implementación — Asistente Virtual de la Tienda

## Contexto

Una tienda online quiere automatizar respuestas frecuentes con un asistente inteligente
que reconoce 10 intenciones de cliente: saludos, despedidas, estado de pedido, medios de
pago, horarios, devoluciones, ubicación, promociones, contacto humano y facturación.

El modelo de clasificación de intención ya fue entrenado (notebook `Evaluacion_3.ipynb`,
carpeta padre) y exportado en tres artefactos dentro de este directorio:

| Archivo | Rol |
|---|---|
| `intent_recognition_model.keras` | Red neuronal (Dense 32→16→10, softmax) |
| `tfidf_vectorizer.joblib` | Vectorizador TF-IDF (263 features, unigramas+bigramas) |
| `label_encoder.joblib` | Mapea índice de clase → nombre de intención |

Este plan cubre las tres etapas necesarias para llevar ese modelo a un asistente
usable en producción.

## Etapa 1 — Definición de requerimientos

**Funcionales:**
- Interfaz tipo chat (no formulario suelto): el usuario escribe, el asistente responde
  como si fuera un agente de atención al cliente.
- El asistente debe identificar la intención del mensaje y devolver una respuesta
  acorde (2 respuestas posibles por intención, elegidas al azar para sonar más natural).
- Umbral de confianza: si la probabilidad de la predicción es menor a 0.3, el asistente
  no debe inventar una respuesta — debe admitir que no entendió y ofrecer derivar a un
  humano. Esto evita respuestas erróneas que frustren al cliente.
- Se debe mostrar la intención detectada y el nivel de confianza junto a cada respuesta,
  para que se pueda auditar el comportamiento del modelo durante las pruebas.

**No funcionales:**
- Gestión de dependencias con `uv` (reproducible, lockfile versionado).
- Despliegue gratuito y público en Streamlit Community Cloud, conectado a un repo Git.
- No se reentrena el modelo: se reutilizan los artefactos `.keras` / `.joblib` tal cual.

**Riesgos aceptados (heredados del modelo, fuera de alcance de este trabajo):**
- Dataset de entrenamiento pequeño (60 ejemplos, 6 por intención) → el modelo puede
  fallar con frases fuera del vocabulario de entrenamiento o con errores ortográficos
  graves. El umbral de confianza mitiga el síntoma, no la causa.

## Etapa 2 — Desarrollo

Archivos creados en este directorio:

- **`pyproject.toml`** — proyecto `uv`, Python `>=3.12,<3.13` (TensorFlow todavía no
  soporta 3.13+). Dependencias: `streamlit`, `tensorflow-cpu`, `scikit-learn==1.6.1`
  (fijado a la versión exacta con la que se entrenaron los `.joblib`, para evitar
  `InconsistentVersionWarning` o fallas de unpickling), `joblib`, `numpy`.
- **`app.py`** — aplicación Streamlit:
  - Carga los 3 artefactos una sola vez con `@st.cache_resource`.
  - Replica exactamente la función `predecir()` del notebook original (vectorizar →
    predecir → umbral 0.3 → `random.choice` sobre las respuestas de la intención).
  - UI de chat con `st.chat_message` + `st.session_state.messages` (historial persiste
    durante la sesión del usuario).
  - Cada respuesta del asistente muestra `[INTENCION · confianza%]` para trazabilidad.

Comandos usados:
```bash
uv python install 3.12
uv init --no-readme --python 3.12 --name intent-assistant .
uv add streamlit tensorflow-cpu scikit-learn joblib numpy
uv run streamlit run app.py
```

## Etapa 3 — Puesta en producción

1. Repo Git ya inicializado en este directorio (lo crea `uv init`). Hacer commit inicial
   con `pyproject.toml`, `uv.lock`, `app.py`, los 3 artefactos del modelo y este plan.
2. Crear repositorio remoto en GitHub y hacer push (`gh repo create` o manual).
3. En https://share.streamlit.io: conectar el repo, seleccionar `app.py` como entrypoint.
   Streamlit Cloud detecta `pyproject.toml` + `uv.lock` automáticamente. Si la resolución
   de dependencias falla en el build, alternativa de respaldo: generar
   `requirements.txt` con `uv export --format requirements-txt > requirements.txt`.
4. Vigilar el log de build: TensorFlow es la dependencia más pesada del free tier;
   por eso se usa `tensorflow-cpu` (sin soporte CUDA) en vez de `tensorflow`.
5. Smoke test en la URL pública: una frase por cada una de las 10 intenciones, más una
   frase fuera de vocabulario para confirmar que el umbral de confianza funciona.

## Verificación realizada en este entorno

- `uv run streamlit run app.py` levanta sin errores de import.
- Pipeline de predicción probado directamente (sin UI):
  - "Hola" → `saludos`, confianza ~0.99
  - "¿Dónde está mi pedido?" → `estado_pedido`, confianza ~0.99
  - "¿Cuál es su horario?" → `horarios`, confianza ~0.98
  - "quiero comprarme un elefante rosado de madera" → confianza 0.26 (< umbral 0.3) →
    mensaje de "no entendí" ✅
- Servidor Streamlit arrancado en modo headless sin excepciones.

## Pendiente (a ejecutar por el usuario)

- Crear repo en GitHub y hacer push.
- Conectar el repo en Streamlit Community Cloud y completar el deploy.
