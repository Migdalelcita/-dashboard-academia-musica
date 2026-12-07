"""Dashboard · Deserción en una academia de música (INC-2505, U6)."""
import hashlib, hmac, inspect
import numpy as np, pandas as pd, streamlit as st
import plotly.express as px, plotly.graph_objects as go
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

st.set_page_config(page_title="Deserción en la academia", page_icon="🎼", layout="wide")

AZUL, NARANJA, AQUA, VIOLETA, GRIS = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#9a9a9a"
COLORES = {"Constantes": AZUL, "Ocupados que faltan": VIOLETA, "Principiantes sin rutina": NARANJA}
FEATS = ["horas_practica_semana", "asistencia_pct", "calif_progreso", "edad", "meses_inscrito"]
ETIQ = {"horas_practica_semana": "Horas de práctica por semana", "asistencia_pct": "% de asistencia",
        "calif_progreso": "Calificación de progreso (1–10)", "edad": "Edad (años)", "meses_inscrito": "Meses inscrito"}
NUM = list(ETIQ)
ACCIONES = {
    "Constantes": "No gastar recursos de rescate. Reconocerlos y aprovecharlos: recitales, repertorio retador y alumno-mentor que acompañe a los principiantes.",
    "Ocupados que faltan": "Resolver el obstáculo del horario: clases de reposición, bloques de fin de semana o noche y aviso temprano cuando faltan dos clases seguidas.",
    "Principiantes sin rutina": "Crear el hábito: plan de práctica de 15 min diarios, metas semanales pequeñas, repertorio de canciones que les gusten, mini-recital al tercer mes y contacto con madres, padres o tutores.",
}
st.markdown("""<style>.block-container{padding-top:1.6rem;max-width:1250px}
div[data-testid="stMetric"]{background:rgba(127,127,127,.08);padding:.7rem 1rem;border-radius:10px}
.accion{border-left:5px solid var(--c);padding:.5rem .9rem;margin:.4rem 0;background:rgba(127,127,127,.07);border-radius:0 8px 8px 0}</style>""",
            unsafe_allow_html=True)


# ------------------------------------------------------------------ lógica de análisis
def tukey(s):
    q1, q3 = s.quantile([.25, .75]); i = q3 - q1
    return q1 - 1.5 * i, q3 + 1.5 * i


@st.cache_data
def cargar():
    return pd.read_csv("datos_academia_musica.csv")


@st.cache_data
def limpiar(df):
    out = df.copy()
    for c in ["asistencia_pct", "calif_progreso"]:                # imputación por mediana
        out[c] = out[c].fillna(df[c].median())
    lo, hi = tukey(df["horas_practica_semana"].dropna()); tope = (max(lo, 0), hi)   # capping con Tukey
    out["horas_practica_semana"] = out["horas_practica_semana"].clip(*tope)
    return out, tope


@st.cache_data
def silueta(Z, ks=tuple(range(2, 9))):
    return {k: silhouette_score(Z, KMeans(k, n_init=10, random_state=42).fit_predict(Z)) for k in ks}


@st.cache_data
def segmentar(limpio, k):
    Z = StandardScaler().fit_transform(limpio[FEATS])             # z-score
    d = limpio.assign(cluster=KMeans(k, n_init=10, random_state=42).fit_predict(Z))
    P = PCA(2, random_state=0).fit_transform(Z)
    d["pc1"], d["pc2"] = P[:, 0], P[:, 1]
    if k == 3:                                                    # nombres según el rasgo dominante
        pr = d.groupby("cluster")[FEATS].mean(); nom = {}
        i = pr["calif_progreso"].idxmax(); nom[i] = "Constantes"; pr = pr.drop(index=i)
        i = pr["asistencia_pct"].idxmin(); nom[i] = "Ocupados que faltan"; pr = pr.drop(index=i)
        nom[pr.index[0]] = "Principiantes sin rutina"
        d["segmento"] = d["cluster"].map(nom)
    else:
        d["segmento"] = "Grupo " + (d["cluster"] + 1).astype(str)
    mm = pd.DataFrame(MinMaxScaler().fit_transform(d[FEATS]), columns=FEATS, index=d.index)  # min-max para radar
    return d, mm


def t_student(a, b, alfa=.05):
    na, nb = len(a), len(b); gl = na + nb - 2
    sp2 = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / gl
    ee = np.sqrt(sp2 * (1 / na + 1 / nb)); dif = a.mean() - b.mean(); tc = stats.t.ppf(1 - alfa / 2, gl)
    t, p = stats.ttest_ind(a, b, equal_var=True)
    return dict(dif=dif, lo=dif - tc * ee, hi=dif + tc * ee, t=t, p=p, gl=gl, d=dif / np.sqrt(sp2))


def estilo(fig, h=380):
    fig.update_layout(template="plotly_white", height=h, margin=dict(l=10, r=10, t=50, b=10),
                      title_font_size=16, legend_title_text="")
    return fig



# ------------------------------------------------------------------ protección de datos personales
def obtener_sal():
    """La sal es un secreto: en producción vive en «Secrets» de Streamlit, nunca en GitHub."""
    try:
        return st.secrets["SAL"]
    except Exception:
        return "sal-de-demostracion"


def seudonimo(texto, sal):
    """Convierte un dato identificable (p. ej. un nombre) en un código que no se puede revertir."""
    clave = sal.encode("utf-8")
    mensaje = texto.strip().lower().encode("utf-8")
    return "A" + hmac.new(clave, mensaje, hashlib.sha256).hexdigest()[:8].upper()


def rango_edad(edad):
    """Generaliza la edad exacta en un rango, para que nadie se distinga por su edad."""
    if edad <= 12: return "7–12"
    if edad <= 17: return "13–17"
    if edad <= 29: return "18–29"
    if edad <= 44: return "30–44"
    return "45+"


def tamanos_de_grupo(df, columnas):
    """k-anonimato: cuántos alumnos comparten exactamente las mismas características."""
    return df.groupby(columnas, observed=True).size()


def ocultar_celdas_pequenas(tabla, k=5):
    """Supresión: una celda con menos de k alumnos se muestra como «<k»."""
    return tabla.astype(object).where((tabla >= k) | (tabla == 0), f"<{k}")


# ------------------------------------------------------------------ datos
crudo = cargar()
limpio_all, tope = limpiar(crudo)

# ------------------------------------------------------------------ barra lateral (interactividad)
with st.sidebar:
    st.header("🎛️ Filtros")
    estados = st.multiselect("Estado", ["Activo", "Desertó"], default=["Activo", "Desertó"])
    mods = st.multiselect("Modalidad", ["Individual", "Grupal"], default=["Individual", "Grupal"])
    instrs = st.multiselect("Instrumento", sorted(crudo["instrumento"].unique()), default=sorted(crudo["instrumento"].unique()))
    usar_limpio = st.toggle("Usar datos limpios", value=True,
                            help="Activado: imputación por mediana + capping. Desactivado: datos tal como llegaron.")
    st.divider()
    st.header("🧩 Segmentación")
    k_sel = st.slider("Número de grupos (k)", 2, 8, 3, help="El análisis recomienda el k con mayor coeficiente de silueta.")
    st.caption("Los segmentos se calculan con **todos** los alumnos; los filtros solo cambian lo que ves.")

base = limpio_all if usar_limpio else crudo
mask = crudo["estado"].isin(estados) & crudo["modalidad"].isin(mods) & crudo["instrumento"].isin(instrs)
vista = base[mask]
if vista.empty:
    st.warning("Los filtros no dejan ningún alumno. Amplía la selección en la barra lateral."); st.stop()

Zall = StandardScaler().fit_transform(limpio_all[FEATS])
sil = silueta(Zall); K_OPT = max(sil, key=sil.get)
seg, MM = segmentar(limpio_all, k_sel)
seg_v = seg[mask]
des_global = (crudo["estado"] == "Desertó").mean() * 100

# ------------------------------------------------------------------ encabezado
st.title("🎼 La deserción no es pareja: tres tipos de alumno necesitan tres apoyos distintos")
st.caption("Proyecto final · INC-2505 Análisis y exploración de datos · Zabdi, Instituto Tecnológico de Cuautla · "
           "Datos **simulados** (500 alumnos de una academia de música)")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Alumnos en la vista", f"{len(vista):,}")
c2.metric("Mediana de horas de práctica", f"{vista['horas_practica_semana'].median():.1f}")
c3.metric("Mediana de asistencia", f"{vista['asistencia_pct'].median():.0f} %")
c4.metric("Deserción en la vista", f"{(vista['estado'].eq('Desertó').mean() * 100):.0f} %")

tabs = st.tabs(["1 · Problemática", "2 · Privacidad", "3 · Explorar", "4 · Limpieza", "5 · Inferencia", "6 · Segmentos", "7 · Recomendación"])

# ------------------------------------------------------------------ 1 problemática
with tabs[0]:
    st.subheader(f"{des_global:.0f} % de los alumnos abandonó la academia, y no todos por la misma razón")
    a, b = st.columns([3, 2])
    with a:
        st.markdown("""
**Problemática.** Muchas academias de música pierden a una parte importante de sus alumnos en los primeros meses: se inscriben con ilusión, dejan de practicar, faltan a clase y abandonan. Cada alumno que se va es un instrumento que no se aprende, ingresos que se pierden y una oportunidad de desarrollo que se cierra. Una academia pequeña no puede dar apoyo personalizado a todos y necesita decidir **a quién** apoyar y **cómo**.

**Pregunta de decisión.** ¿Qué tipos de alumno hay, cuáles tienen mayor riesgo de abandonar y qué apoyo distinto necesita cada uno?

**Dataset.** 500 alumnos, un registro por alumno: edad, instrumento, modalidad, horas de práctica por semana, % de asistencia, meses inscrito, calificación de progreso (del maestro) y estado (Activo o Desertó). **Simulado por mí** con un generador propio y reproducible, con nulos y atípicos introducidos a propósito (12 alumnos con 30–70 h/semana de práctica; asistencia sin registrar en clases grupales; alumnos nuevos sin primera evaluación).
""")
    with b:
        st.markdown("##### 🔒 Ética y privacidad")
        st.markdown("""
- **Riesgo:** hay **menores de edad** y una evaluación del maestro. Etiquetar a un niño como «en riesgo» puede cambiar cómo lo tratan.
- **Protocolo si fueran datos reales:** consentimiento de madres, padres o tutores · sin nombre ni contacto · ID seudonimizado · los segmentos sirven para **ofrecer apoyo**, nunca para excluir o sancionar · etiquetas de riesgo no compartidas ni públicas · acceso solo de dirección y maestros.
- Los datos de este proyecto **no pertenecen a alumnos reales**.
""")
    with st.expander("Ver tipos de variable"):
        st.dataframe(pd.DataFrame({
            "variable": crudo.columns,
            "tipo": ["Identificador", "Numérica discreta", "Categórica nominal", "Categórica nominal", "Numérica continua",
                     "Numérica continua", "Numérica discreta", "Numérica continua", "Categórica nominal"],
            "nulos": crudo.isna().sum().values}), hide_index=True, width="stretch")

# ------------------------------------------------------------------ 2 privacidad
with tabs[1]:
    st.subheader("Los alumnos se protegen antes de analizar: el dashboard nunca recibe nombres ni contactos")
    sal = obtener_sal()

    st.markdown("#### 1 · De la ficha de inscripción a la tabla del análisis")
    st.caption("La ficha de la izquierda es un **ejemplo inventado** para mostrar la idea: no existe en este proyecto ni en el repositorio.")
    ficha = pd.DataFrame({"nombre completo": ["Alumno de Ejemplo Uno", "Alumna de Ejemplo Dos", "Alumno de Ejemplo Tres"],
                          "teléfono": ["000 000 0001", "000 000 0002", "000 000 0003"],
                          "edad exacta": [9, 16, 41], "instrumento": ["Piano", "Guitarra", "Canto"]})
    tabla_an = pd.DataFrame({"id_alumno": [seudonimo(n, sal) for n in ficha["nombre completo"]],
                             "rango_edad": [rango_edad(e) for e in ficha["edad exacta"]], "instrumento": ficha["instrumento"]})
    a, b = st.columns(2)
    a.markdown("**Antes** · lo que NO debe llegar al análisis"); a.dataframe(ficha, hide_index=True, width="stretch")
    b.markdown("**Después** · lo que sí usa el análisis"); b.dataframe(tabla_an, hide_index=True, width="stretch")
    st.caption("Se eliminan nombre y teléfono, la edad pasa a rango y el nombre se convierte en un código. "
               "Los códigos de `id_alumno` del dataset de este proyecto ya son seudónimos: no se pueden relacionar con ninguna persona.")

    st.markdown("#### 2 · Pruébalo: un código que no se puede deshacer")
    nombre = st.text_input("Escribe un nombre inventado (nunca uno real)", value="Alumno de Ejemplo Uno")
    if nombre.strip():
        c1, c2, c3 = st.columns(3)
        c1.metric("Código con tu texto", seudonimo(nombre, sal))
        c2.metric("Cambiando una sola letra", seudonimo(nombre + "x", sal))
        c3.metric("Con otra sal secreta", seudonimo(nombre, sal + "-otra"))
        st.caption("Mismo nombre y misma sal dan siempre el mismo código, así que se puede seguir a un alumno entre tablas sin saber quién es. "
                   "Un cambio mínimo, o una sal distinta, produce un código totalmente diferente, y desde el código no se recupera el nombre.")

    st.markdown("#### 3 · Técnicas aplicadas")
    st.dataframe(pd.DataFrame({
        "Técnica": ["Minimización", "Seudonimización", "Generalización", "Supresión de celdas pequeñas", "Control de acceso", "Uso limitado"],
        "Qué se hace": ["No se guardan nombre, teléfono, domicilio ni correo; solo las variables que el análisis necesita",
                        "El nombre se cambia por un código con HMAC-SHA256 y una sal secreta",
                        "La edad exacta se convierte en rangos (7–12, 13–17, 18–29, 30–44, 45+)",
                        "En tablas públicas, una celda con menos de 5 alumnos se muestra como «<5»",
                        "La sal vive en los Secrets de Streamlit y no en GitHub; el repositorio solo tiene datos ya protegidos",
                        "Los segmentos sirven para ofrecer apoyo, nunca para sancionar ni etiquetar públicamente a un alumno"]}),
        hide_index=True, width="stretch")

    st.markdown("#### 4 · ¿Se puede reconocer a alguien por sus características? (k-anonimato)")
    modo = st.radio("Edad en la tabla", ["Exacta", "En rangos"], horizontal=True)
    df_k = crudo.assign(rango_edad=crudo["edad"].map(rango_edad))
    qi = ["edad" if modo == "Exacta" else "rango_edad", "instrumento", "modalidad"]
    g = tamanos_de_grupo(df_k, qi)
    k1, k2, k3 = st.columns(3)
    k1.metric("Alumnos únicos (grupo de 1)", int((g == 1).sum()))
    k2.metric("Alumnos en grupos de menos de 5", int(g[g < 5].sum()))
    k3.metric("Grupos distintos", len(g))
    st.caption(f"Combinando {', '.join(qi)}, un grupo pequeño significa que cualquiera que conozca a un alumno podría reconocerlo en la tabla. "
               "Con la edad exacta casi todos quedan en grupos pequeños; con rangos, casi todos quedan mezclados con otros.")
    pub = pd.crosstab(df_k["rango_edad"], df_k["instrumento"]).reindex(["7–12", "13–17", "18–29", "30–44", "45+"])
    st.markdown("**Tabla que sí se puede mostrar en público** (celdas con menos de 5 ocultas)")
    st.dataframe(ocultar_celdas_pequenas(pub).astype(str), width="stretch")

    st.markdown("#### 5 · El código que hace todo esto")
    st.caption("Este es el código real de `app.py`, leído del propio archivo: lo que ves aquí es lo que se ejecuta.")
    for f in (seudonimo, rango_edad, tamanos_de_grupo, ocultar_celdas_pequenas, obtener_sal):
        with st.expander(f"{f.__name__}()"):
            st.code(inspect.getsource(f), language="python")

    st.warning("**Límites.** En una academia chica, quien conoce a los alumnos puede deducir quién es quién aunque no haya nombres: por eso se generalizan las edades y se ocultan los grupos pequeños. "
               "Con datos reales de menores hace falta además el consentimiento de madres, padres o tutores y revisar la normativa mexicana de protección de datos personales.")

# ------------------------------------------------------------------ 3 explorar
with tabs[2]:
    v = st.selectbox("Variable a explorar", NUM, format_func=ETIQ.get)
    s = vista[v].dropna()
    lo, hi = tukey(crudo[v].dropna())
    n_out = int(((s < lo) | (s > hi)).sum())
    st.subheader(f"{ETIQ[v]}: mediana de {s.median():.1f} y {n_out} valores atípicos por regla de Tukey")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Media", f"{s.mean():.1f}"); m2.metric("Mediana", f"{s.median():.1f}")
    m3.metric("Desv. estándar", f"{s.std():.1f}"); m4.metric("Rango", f"{s.max() - s.min():.1f}")
    g1, g2 = st.columns(2)
    f = px.histogram(s, nbins=30, color_discrete_sequence=[AZUL]); f.update_layout(showlegend=False, xaxis_title=ETIQ[v], yaxis_title="Alumnos")
    g1.plotly_chart(estilo(f.update_layout(title="Histograma")), width="stretch")
    f = px.box(vista, x="estado", y=v, color="estado", points="outliers", category_orders={"estado": ["Activo", "Desertó"]},
               color_discrete_map={"Activo": AZUL, "Desertó": NARANJA})
    f.update_layout(showlegend=False, xaxis_title="", yaxis_title=ETIQ[v])
    g2.plotly_chart(estilo(f.update_layout(title="Diagrama de caja por estado")), width="stretch")
    st.caption(f"Límites de Tukey (Q1 − 1.5·IQR, Q3 + 1.5·IQR) sobre los datos originales: **[{max(lo, 0) if v != 'calif_progreso' else lo:.1f}, {hi:.1f}]**.")
    if v == "horas_practica_semana":
        st.info("Los alumnos por encima de ~13.5 h/semana son **errores de captura o autorreporte exagerado**: nadie practica 30–70 h a la semana. "
                "No son alumnos súper dedicados; distorsionan promedios, la prueba t y los grupos.")
    if v == "asistencia_pct":
        nul = crudo.groupby("modalidad")["asistencia_pct"].apply(lambda x: x.isna().mean() * 100).round(1)
        st.info(f"Datos faltantes de asistencia: {', '.join(f'{k} {x} %' for k, x in nul.items())}. En clases grupales casi no se pasa lista.")

# ------------------------------------------------------------------ 3 limpieza
with tabs[3]:
    n_cap = int((crudo["horas_practica_semana"] > tope[1]).sum())
    sd0, sd1 = crudo["horas_practica_semana"].std(), limpio_all["horas_practica_semana"].std()
    st.subheader(f"Limpiar baja la desviación de la práctica de {sd0:.1f} a {sd1:.1f} h sin perder ningún alumno")
    st.markdown(f"""
| Problema | Técnica | ¿Por qué esa y no otra? |
|---|---|---|
| Nulos en asistencia y calificación | **Imputación por mediana** | La media se mueve con extremos; eliminar filas perdería ~17 % de los alumnos (casi 3 de cada 10 de los grupales). |
| {n_cap} alumnos con 30–70 h/semana | **Capping** en el límite de Tukey | Existen y tienen asistencia y progreso válidos; borrarlos sería perder alumnos. |
| Escalas distintas | **z-score** (K-means) | K-means usa distancias: sin escalar, la asistencia (0–100) pesaría más que la práctica (0–13). |
| Comparar perfiles | **Min-max 0–1** (radar) | Quiero 0 = mínimo y 1 = máximo por variable. |
""")
    v3 = st.selectbox("Variable (antes vs. después)", ["horas_practica_semana", "asistencia_pct", "calif_progreso"], format_func=ETIQ.get, key="v3")
    d3 = pd.concat([pd.DataFrame({"valor": crudo[v3], "versión": "Antes"}), pd.DataFrame({"valor": limpio_all[v3], "versión": "Después"})]).dropna()
    f = px.box(d3, x="valor", y="versión", color="versión", orientation="h", color_discrete_map={"Antes": NARANJA, "Después": AZUL})
    f.update_layout(showlegend=False, xaxis_title=ETIQ[v3], yaxis_title="", title="Antes vs. después de la limpieza")
    st.plotly_chart(estilo(f, 300), width="stretch")
    c3_ = ["horas_practica_semana", "asistencia_pct", "calif_progreso"]
    st.dataframe(pd.DataFrame({"media antes": crudo[c3_].mean(), "media después": limpio_all[c3_].mean(),
                               "desv. antes": crudo[c3_].std(), "desv. después": limpio_all[c3_].std(),
                               "máx. antes": crudo[c3_].max(), "máx. después": limpio_all[c3_].max()}).round(2)
                 .rename(index=ETIQ), width="stretch")
    st.caption("La limpieza cambia las conclusiones: sin ella la prueba t no detecta diferencia (pestaña 5) y la silueta sugiere k = 4 en lugar de k = 3 (pestaña 6).")

# ------------------------------------------------------------------ 4 inferencia
with tabs[4]:
    st.subheader("Quienes desertan practicaban menos, y practicar se asocia con progresar en los tres tipos de alumno")
    st.markdown("#### Prueba t de Student: horas de práctica, Desertó vs. Activo")
    st.markdown("**H₀:** μ(Desertó) = μ(Activo) · **H₁:** μ(Desertó) ≠ μ(Activo) · α = 0.05")
    base_t = base[base["modalidad"].isin(mods) & base["instrumento"].isin(instrs)]
    a = base_t.loc[base_t.estado == "Desertó", "horas_practica_semana"]; b = base_t.loc[base_t.estado == "Activo", "horas_practica_semana"]
    if len(a) > 2 and len(b) > 2:
        r = t_student(a, b); w = stats.ttest_ind(a, b, equal_var=False); lev = stats.levene(a, b)
        x1, x2, x3, x4 = st.columns(4)
        x1.metric("Diferencia de medias", f"{r['dif']:.2f} h"); x2.metric("IC 95 %", f"[{r['lo']:.2f}, {r['hi']:.2f}]")
        x3.metric("Valor p", f"{r['p']:.1e}"); x4.metric("d de Cohen", f"{r['d']:.2f}")
        f = go.Figure()
        f.add_trace(go.Scatter(x=[r["dif"]], y=["Desertó − Activo"], mode="markers", marker=dict(size=12, color=AZUL),
                               error_x=dict(type="data", symmetric=False, array=[r["hi"] - r["dif"]], arrayminus=[r["dif"] - r["lo"]], color=AZUL, thickness=3)))
        f.add_vline(x=0, line_dash="dot", line_color=GRIS); f.update_layout(title="Diferencia de horas con su intervalo de confianza al 95 %", showlegend=False, xaxis_title="Horas por semana")
        st.plotly_chart(estilo(f, 230), width="stretch")
        dec = "se **rechaza H₀**" if r["p"] < .05 else "**no se rechaza H₀**"
        st.markdown(f"**Interpretación.** p = {r['p']:.1e} → {dec}. Con 95 % de confianza, los alumnos que desertan practican entre "
                    f"{abs(r['hi']):.1f} y {abs(r['lo']):.1f} h {'menos' if r['dif'] < 0 else 'más'} por semana; el intervalo {'no ' if r['lo'] > 0 or r['hi'] < 0 else ''}incluye el 0.")
        st.caption(f"Supuestos: observaciones independientes (un alumno por fila); n = {len(a)} y {len(b)} (Teorema del Límite Central). "
                   f"Levene p = {lev.pvalue:.2f} (varianzas {'desiguales' if lev.pvalue < .05 else 'similares'}); control con Welch: p = {w.pvalue:.1e}. "
                   "Es una asociación: practicar menos puede causar el abandono o ser síntoma de que el alumno ya perdió interés. "
                   "Prueba el interruptor «Usar datos limpios»: con los datos crudos la diferencia desaparece.")
    else:
        st.info("Selecciona ambos estados para ver la prueba t.")

    st.markdown("#### Regresión lineal simple y correlación de Pearson")
    cx = st.columns([1, 1, 2])
    xv = cx[0].selectbox("Variable X", [c for c in NUM if c != "calif_progreso"], index=0, format_func=ETIQ.get)
    por_seg = cx[1].toggle("Colorear por segmento", value=False)
    d4 = seg_v[[xv, "calif_progreso", "segmento"]].dropna()
    if len(d4) > 3:
        reg = stats.linregress(d4[xv], d4["calif_progreso"])
        f = px.scatter(d4, x=xv, y="calif_progreso", color="segmento" if por_seg else None, opacity=.55,
                       color_discrete_map=COLORES, color_discrete_sequence=[AZUL], labels={xv: ETIQ[xv], "calif_progreso": "Calificación de progreso"})
        xs = np.array([d4[xv].min(), d4[xv].max()])
        f.add_trace(go.Scatter(x=xs, y=reg.intercept + reg.slope * xs, mode="lines", line=dict(color=NARANJA if not por_seg else "#333", width=3), name="Recta de regresión"))
        f.update_layout(title=f"r = {reg.rvalue:.2f} · R² = {reg.rvalue ** 2:.2f} · progreso = {reg.intercept:.1f} + {reg.slope:.2f}·X")
        st.plotly_chart(estilo(f, 400), width="stretch")
        st.markdown(f"**H₀:** ρ = 0 → p = {reg.pvalue:.1e}. Por cada unidad más en *{ETIQ[xv]}*, la calificación cambia en promedio {reg.slope:.2f} puntos.")
        if xv == "horas_practica_semana" and len(seg_v["segmento"].unique()) > 1:
            fil = []
            for sg, dd in seg_v.groupby("segmento"):
                if len(dd) > 3: fil.append({"segmento": sg, "n": len(dd), "r dentro del segmento": round(stats.pearsonr(dd[xv], dd["calif_progreso"])[0], 2)})
            st.dataframe(pd.DataFrame(fil), hide_index=True, width="stretch")
            st.warning("**Limitación:** la correlación global es más fuerte que la de cada segmento, porque los segmentos difieren entre sí. "
                       "Además, quien progresa se motiva y practica más: la relación puede ir en ambos sentidos. **Correlación no implica causalidad.**")

# ------------------------------------------------------------------ 5 segmentos
with tabs[5]:
    st.subheader(f"La silueta es máxima con k = {K_OPT}: los alumnos forman {K_OPT} grupos bien separados")
    if k_sel != K_OPT:
        st.warning(f"Elegiste k = {k_sel}; la silueta recomienda k = {K_OPT} (silueta {sil[K_OPT]:.3f} vs. {sil[k_sel]:.3f}).")
    a, b = st.columns([2, 3])
    with a:
        f = go.Figure(go.Scatter(x=list(sil), y=list(sil.values()), mode="lines+markers", line=dict(color=AZUL, width=3), marker=dict(size=9)))
        f.add_trace(go.Scatter(x=[k_sel], y=[sil[k_sel]], mode="markers", marker=dict(size=16, color=NARANJA, symbol="circle-open", line=dict(width=3))))
        f.update_layout(title="Coeficiente de silueta por k", xaxis_title="k", yaxis_title="Silueta", showlegend=False)
        st.plotly_chart(estilo(f, 360), width="stretch")
    with b:
        f = px.scatter(seg_v, x="pc1", y="pc2", color="segmento", color_discrete_map=COLORES, opacity=.65,
                       hover_data={"pc1": False, "pc2": False, "horas_practica_semana": ":.1f", "asistencia_pct": ":.0f", "edad": True})
        f.update_layout(title="Mapa de alumnos (proyección PCA)", xaxis_title="Componente 1", yaxis_title="Componente 2")
        st.plotly_chart(estilo(f, 360), width="stretch")

    perfil = seg_v.groupby("segmento")[FEATS].mean().round(1)
    perfil["alumnos"] = seg_v["segmento"].value_counts()
    perfil["% deserción"] = seg_v.groupby("segmento")["estado"].apply(lambda s: round((s == "Desertó").mean() * 100))
    st.dataframe(perfil.rename(columns=ETIQ), width="stretch")

    if k_sel == 3:
        det = perfil["% deserción"].reindex(list(COLORES)).dropna()
        f = go.Figure(go.Bar(x=det.index, y=det.values, marker_color=[COLORES[s] for s in det.index], text=[f"{v:.0f} %" for v in det.values], textposition="outside"))
        f.update_layout(title="Deserción por segmento", yaxis_title="% que desertó", yaxis_range=[0, max(60, det.max() + 10)])
        st.plotly_chart(estilo(f, 320), width="stretch")

    mm = MM.assign(segmento=seg["segmento"]).loc[mask].groupby("segmento")[FEATS].mean()
    f = go.Figure(); nombres = ["Práctica", "Asistencia", "Progreso", "Edad", "Meses"]
    for sg, row in mm.iterrows():
        f.add_trace(go.Scatterpolar(r=list(row) + [row.iloc[0]], theta=nombres + [nombres[0]], name=sg, line=dict(color=COLORES.get(sg), width=3), fill="toself", opacity=.35))
    f.update_layout(title="Perfil de cada segmento (escala min-max 0–1)", polar=dict(radialaxis=dict(range=[0, 1])))
    st.plotly_chart(estilo(f, 420), width="stretch")

    if k_sel == 3:
        st.markdown("#### Una acción distinta para cada segmento")
        for sg, txt in ACCIONES.items():
            st.markdown(f"<div class='accion' style='--c:{COLORES[sg]}'><b>{sg}</b> ({int((seg_v['segmento'] == sg).sum())} alumnos en la vista): {txt}</div>", unsafe_allow_html=True)
    else:
        st.info("Cambia k a 3 para ver los segmentos con nombre y su acción recomendada.")

# ------------------------------------------------------------------ 6 recomendación
with tabs[6]:
    st.subheader("Recomendación: apoyar primero a los Principiantes sin rutina y a los Ocupados que faltan")
    st.markdown(f"""
**1 · Resultado.** {des_global:.0f} % de los alumnos desertó, pero el riesgo no es parejo: **5 %** en *Constantes*, **36 %** en *Ocupados que faltan* y **45 %** en *Principiantes sin rutina* (silueta {sil[3]:.2f}, máxima en k = 3).

**2 · Comparación.** Un principiante sin rutina abandona **9 veces más** que un alumno constante. Quienes desertan practicaban en promedio unas **1.5 h menos por semana** (IC 95 % que no incluye el 0, con datos limpios).

**3 · Interpretación.** No todos se van por lo mismo: los principiantes casi no practican; los ocupados sí practican pero faltan por horarios. *Sabemos* que los grupos existen y que difieren en riesgo; *no sabemos* si practicar más reduce el abandono (puede ser síntoma y no causa) ni si estos apoyos funcionarán.

**4 · Propuesta.** (a) **Principiantes sin rutina:** plan de 15 min diarios, metas semanales, repertorio que les guste, mini-recital al tercer mes y contacto con tutores. (b) **Ocupados que faltan:** clases de reposición y bloques de fin de semana o noche. (c) **Constantes:** alumnos-mentores. En paralelo, pasar lista en todas las clases grupales (~28 % sin dato).

**5 · Decisión solicitada.** Aprobar un piloto de un trimestre con los dos primeros grupos y medir si baja su deserción.
""")
    st.caption("Límites: datos simulados de 500 alumnos; los hallazgos son asociaciones, no causas. Los segmentos sirven para ofrecer apoyo, nunca para etiquetar a una persona.")
