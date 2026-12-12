# Bitácora de Iteración — Curso EDPs de Calor y Aerodinámica con Computación Cuántica (Qiskit 2.6.3)

- **Versión:** `v1.0.0` (registro documental local; `git` no está instalado en el `PATH` de Windows)
- **Fecha:** 12 de diciembre de 2026
- **Directorio raíz:** `c:\agent_master\ecuacionesdiferenciales\curso_edp_cuantica`
- **Estado:** Cierre verificado (`all_valid: true`, `0` errores en `course_quality_auditor.py`). Servidor local `http://localhost:8765/` detenido limpiamente.

---

## 1. Entorno y Auditoría Verificados

- **Entorno Python:** `c:\agent_master\.venv` (`qiskit 2.6.3`, `qiskit-aer 0.18.4`, `matplotlib`, `Pillow`).
- **Compuerta de calidad (`course_quality_auditor.py --sync-js`):**
  - `all_valid: true`, `errors: []`.
  - **Cuadernos Jupyter:** `6/6` ejecutados localmente con `SamplerV2` / `AerSimulator` (cero APIs legadas).
  - **Presentación Reveal.js 2D:** `7` stacks horizontales, `56` secciones totales, `0` ocurrencias de `"toy problem"`, `"estilo gif"`, `"estilo ibm"` ni `"sándwich"`.
  - **Sincronización offline SSoT:** `js/notebooks_data.js` (`78,655 B`) sincronizado automáticamente desde los 6 `.ipynb`.

---

## 2. Inventario de Artefactos Verificados (`v1.0.0`)

### 2.1 Datos Compartidos, Portal Offline y Presentación 2D

| Artefacto | Ruta relativa | Tamaño | Descripción / Verificación |
| :--- | :--- | ---: | :--- |
| Dataset SSoT compartido | [`data/edp_toy_problems.json`](./data/edp_toy_problems.json) | `4,969 B` | Parámetros y soluciones exactas de Calor 1D (Dirichlet/periódico), Flujo Potencial 2D (`2×4`) y Advección-Difusión 1D (`4×4`). |
| Portal offline principal | [`index.html`](./index.html) | `22,476 B` | Hub interactivo con buscador, filtros, visor modal de notebooks y encabezado limpio (*Ecuaciones Diferenciales Parciales & Computación Cuántica*). |
| Estilos del portal | [`css/styles.css`](./css/styles.css) | `18,481 B` | Tema claro académico del portal. |
| Lógica del portal y bundle JS | [`js/main.js`](./js/main.js) / [`js/notebooks_data.js`](./js/notebooks_data.js) | `7,981 B` / `78,655 B` | Operación 100 % offline (`file://` y HTTP local). |
| Presentación 2D Reveal.js | [`presentation/edp_cuantica_reveal.html`](./presentation/edp_cuantica_reveal.html) | `74,891 B` | `7` stacks verticales, `56` slides, KaTeX, puentes de 1er año, auditoría dimensional, citas APA 7 verificadas y reproductor cuadro a cuadro. |
| Tema CSS de slides | [`presentation/css/custom-theme.css`](./presentation/css/custom-theme.css) | `11,020 B` | Encapsulado bajo `.reveal` (`?v=20261212-2`), controles `.reveal .gif-btn` y `.reveal .gif-btn.gif-btn-step` con `appearance: none` y `:focus-visible`. |
| Manifiesto cuadro a cuadro | [`presentation/js/gif_frames_manifest.js`](./presentation/js/gif_frames_manifest.js) | `11,674 B` | Índice offline de los `126` cuadros PNG RGB (`presentation/images/frames/`) con duraciones reales (`ms`). |

### 2.2 Cuadernos Jupyter Ejecutados (`6/6`)

| # | Cuaderno | Tamaño | Tema principal |
| :---: | :--- | ---: | :--- |
| `01` | [`notebooks/01_edp_a_operadores_cuanticos.ipynb`](./notebooks/01_edp_a_operadores_cuanticos.ipynb) | `23,189 B` | Calor 1D en diferencias finitas, no-unitariedad de $L$, base de Pauli y $U(t) = e^{iLt}$. |
| `02` | [`notebooks/02_diagonalizacion_qft_calor_1d.ipynb`](./notebooks/02_diagonalizacion_qft_calor_1d.ipynb) | `20,478 B` | Matrices circulantes y circuito espectral $\text{QFT}^\dagger \cdot D(t) \cdot \text{QFT}$. |
| `03` | [`notebooks/03_hhl_calor_estacionario_qiskit2.ipynb`](./notebooks/03_hhl_calor_estacionario_qiskit2.ipynb) | `167,522 B` | Ecuación de Poisson 1D ($A\mathbf{u}=\mathbf{b}$) con HHL en Qiskit `2.6.3` y `SamplerV2`. |
| `04` | [`notebooks/04_vqls_aerodinamica_flujo_potencial.ipynb`](./notebooks/04_vqls_aerodinamica_flujo_potencial.ipynb) | `144,878 B` | Flujo potencial incompresible 2D (`2×4`, 3 qubits), VQLS y $C_p$ de Bernoulli. |
| `05` | [`notebooks/05_adveccion_no_hermitiana_aerodinamica.ipynb`](./notebooks/05_adveccion_no_hermitiana_aerodinamica.ipynb) | `112,925 B` | Advección-difusión 1D no Hermitiana ($A \neq A^\dagger$), dilatación Hermitiana $\tilde{A}$ y ecuaciones normales. |
| `06` | [`notebooks/06_microcaso_a_mano_y_benchmark_ruido.ipynb`](./notebooks/06_microcaso_a_mano_y_benchmark_ruido.ipynb) | `139,390 B` | Micro-caso `2×2` a mano en 1 qubit y benchmark de fidelidad bajo `NoiseModel` en `AerSimulator`. |

### 2.3 Animaciones Pedagógicas (`12` GIFs `1000×520 px` + `126` cuadros PNG)

- **Derivación matemática / cuántica (8 GIFs):** `modos_seno_y_nodos_calor_ibm.gif`, `origen_laplaciano_calor_ibm.gif`, `diagonalizacion_paso_a_paso_ibm.gif`, `diagonalizacion_qft_espectro_ibm.gif`, `hhl_flujo_paso_a_paso_ibm.gif`, `vqls_aerodinamica_bernoulli_ibm.gif`, `adveccion_dilatacion_hermitiana_ibm.gif`, `benchmark_ruido_nisq_vs_hhl_ibm.gif`.
- **Intuición física del fenómeno (4 GIFs):** `fisica_tubo_calor_transitorio.gif`, `fisica_tubo_calor_fuente_poisson.gif`, `fisica_tunel_viento_potencial.gif`, `fisica_viento_adveccion_difusion.gif`.
- **Scripts generadores y extractor:** `build_diag_gifs.py`, `build_module_gifs.py`, `build_physics_gifs.py`, `export_gif_frames.py`.

---

## 3. Mejoras Pedagógicas y Auditoría Físico-Dimensional Aplicadas

1. **Puentes conceptuales de primer año + respaldo bibliográfico:** se explicaron paso a paso derivadas parciales, condiciones de Dirichlet, criterios de selección de $N$ y $\Delta x$ (potencia de 2, Nyquist, CFL/Péclet, condicionamiento $\kappa(A)\propto N^2$) y la derivación explícita de la escala difusiva $\frac{\alpha}{\Delta x^2} = \frac{0.1}{0.2^2} = 2.5\;\text{s}^{-1}$, respaldados por *papers* guía verificados en APA 7 (Linden–Montanaro–Shao, Cao et al., Harrow–Hassidim–Lloyd, Bravo-Prieto et al., Bharadwaj & Sreenivasan).
2. **Auditoría físico-dimensional completa:**
   - **Calor 1D (Módulos 1–2):** se explicitó la convención **CGS ($\text{cm}, \text{s}$) / normalizada** con tabla comparativa de difusividades reales (acero al carbono $\approx 0.12\;\text{cm}^2/\text{s}$, acero inoxidable 304, aluminio, cobre vs. $\alpha = 0.1$) y verificación de estabilidad $r = 0.125 \le 0.5$.
   - **Evolución unitaria $U(t) = e^{iLt}$:** se aclaró que $Lt$ es adimensional en unidades naturales ($\hbar = 1$, $H_{\text{eff}} = -L$).
   - **Poisson / HHL (Módulo 3):** se declararon $[A] = \text{s}^{-1}$, $[\mathbf{b}] = [q/(\rho c_p)] = {}^\circ\text{C}/\text{s}$ y $[\mathbf{u}] = {}^\circ\text{C}$.
   - **Flujo potencial 2D y Bernoulli (Módulo 4):** variables adimensionalizadas respecto a $L_c$ y $U_\infty$ ($U_\infty^* = 1.0$, $\Delta x^* = 0.25$) y $C_p \le 1$ invariante de escala.
   - **Advección-Difusión 1D (Módulo 5):** se precisó $Pe_{\Delta x} = 0.8 < 2$ ($Pe_{\text{global}} = 4.0$, régimen laminar mixto equivalente en CGS a aire lento $c = 1\;\text{cm/s}$, $\nu = 0.25\;\text{cm}^2/\text{s}$) con *upwind* preventivo para monotonicidad y demostración de $A \neq A^\dagger$.
3. **Terminología matemática formal:** se reemplazó el coloquial *"sándwich espectral"* por **Descomposición Espectral** y **Conjugación Unitaria (cálculo funcional espectral)**.
4. **Reproducción interactiva real cuadro a cuadro:** reemplazo del freeze en Frame 0 de `<canvas>` por secuencia PNG real (`⏮ / ⏸ Pausar / ⏭ / ↺`, `Cuadro X/N`, `● En vivo`), CSS encapsulado bajo `.reveal` y *cache-busting* `?v=20261212-2`.

---

## 4. Skills Extraídos y Consolidados en `c:\agent_master\.agents\skills\`

| Skill | Ruta | Aporte permanente a la biblioteca |
| :--- | :--- | :--- |
| **`educational-gif-studio`** (Nuevo) | [`../../.agents/skills/educational-gif-studio/SKILL.md`](../../.agents/skills/educational-gif-studio/SKILL.md) | Estándar `1000×520 px` luz académica, extractor CLI [`extract_gif_frames.py`](../../.agents/skills/educational-gif-studio/scripts/extract_gif_frames.py), controlador [`gif_player.js`](../../.agents/skills/educational-gif-studio/assets/gif_player.js) y estilos [`gif_player.css`](../../.agents/skills/educational-gif-studio/assets/gif_player.css). |
| **`academic-course-builder`** (`21 Skills`) | [`../../.agents/skills/academic-course-builder/SKILL.md`](../../.agents/skills/academic-course-builder/SKILL.md) | Incorporadas `S2.5 conceptual-bridges-and-paper-anchors`, `S4.4 interactive-gif-stepper` y `S6.3 dimensional-and-terminology-audit`. |

---

## 5. Cómo Reanudar o Previsualizar Localmente

```powershell
# Levantar portal y presentación en http://localhost:8765/
c:\agent_master\.venv\Scripts\python.exe -m http.server 8765 --directory c:\agent_master\ecuacionesdiferenciales\curso_edp_cuantica

# Re-auditar cuadernos + presentación y sincronizar notebooks_data.js
c:\agent_master\.venv\Scripts\python.exe c:\agent_master\.agents\skills\academic-course-builder\scripts\course_quality_auditor.py c:\agent_master\ecuacionesdiferenciales\curso_edp_cuantica --sync-js
```
