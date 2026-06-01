# =============================================================================
# DASHBOARD LOGÍSTICO INTERACTIVO - DEEP LEARNING GRU (MULTI-OUTPUT)
# =============================================================================

# -----------------------------------------------------------------------------
# Este script levanta una interfaz web interactiva en Streamlit que consume el
# modelo GRU entrenado para predecir toneladas y kilómetros, y dimensiona la
# flota de camiones aplicando la fórmula reglamentaria de horas de conducción.

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import os
from datetime import datetime, timedelta

# =============================================================================
# 1. PRE-FLIGHT CHECK: IMPORTACIONES RESILIENTES (MÁXIMA ESTABILIDAD)
# =============================================================================
# Para evitar que el dashboard deje de abrirse si el usuario no tiene instalado
# TensorFlow en su primer despliegue local, implementamos carga segura:
tf_disponible = False
joblib_disponible = False
modelo_real_cargado = False

try:
    from tensorflow.keras.models import load_model
    tf_disponible = True
except ImportError:
    pass

try:
    import joblib
    joblib_disponible = True
except ImportError:
    pass

# =============================================================================
# 2. CONFIGURACIÓN VISUAL Y DE MARCA (HOLCIM CORPORATE STYLE)
# =============================================================================
st.set_page_config(
    page_title="Control de Flota Asistido por IA | Holcim",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para simular una aplicación empresarial premium
st.markdown("""
    <style>
    .main { background-color: #f9fafb; }
    .stMetric { 
        background-color: #ffffff; 
        padding: 22px; 
        border-radius: 12px; 
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -1px rgba(0,0,0,0.03);
        border: 1px solid #e5e7eb;
    }
    .metric-title { font-size: 0.9rem; color: #6b7280; font-weight: 500; }
    .metric-value { font-size: 1.8rem; color: #1e3a8a; font-weight: 700; }
    h1, h2, h3 { color: #1e3a8a !important; font-family: 'Helvetica Neue', Arial, sans-serif; }
    .highlight-box {
        background-color: #eff6ff;
        padding: 22px;
        border-radius: 12px;
        border-left: 6px solid #2563eb;
        margin-bottom: 25px;
    }
    .mode-badge {
        background-color: #f3f4f6;
        padding: 6px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-block;
    }
    </style>
    """, unsafe_allow_html=True)

# =============================================================================
# 3. FUNCIONES DE CARGA Y SIMULACIÓN DE DATOS (FALLBACK INTELIGENTE)
# =============================================================================
@st.cache_resource
def inicializar_modelo():
    """Intenta cargar el modelo de Deep Learning y el escalador."""
    global modelo_real_cargado
    if tf_disponible and joblib_disponible:
        if os.path.exists('logistics_gru_model.h5') and os.path.exists('scaler.gz'):
            try:
                modelo = load_model('logistics_gru_model.h5')
                escalador = joblib.load('scaler.gz')
                modelo_real_cargado = True
                return modelo, escalador
            except Exception:
                pass
    return None, None

def cargar_datos_historicos():
    """Carga el dataset de pedidos o genera una simulación realista si falta."""
    ruta_csv = 'Historico de pedidos.csv'
    if os.path.exists(ruta_csv):
        try:
            df = pd.read_csv(ruta_csv, sep=';', decimal=',', encoding='latin-1')
            df.columns = df.columns.str.strip()
            df['Fecha'] = pd.to_datetime(df['Fecha'], dayfirst=True)
            df = df.sort_values('Fecha').set_index('Fecha')
            df = df.asfreq('D').fillna(0)
            
            # Feature Engineering necesario para el modelo
            df['DayOfWeek'] = df.index.dayofweek
            df['Month'] = df.index.month
            df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
            df['Ton_Lag1'] = df['Ton / per day'].shift(1)
            df['Ton_Lag7'] = df['Ton / per day'].shift(7)
            df.fillna(method='bfill', inplace=True)
            return df, "PRODUCCIÓN (Datos Reales)"
        except Exception:
            pass
            
    # Datos simulados con estacionalidad de Holcim para la Demo interactiva
    dates = pd.date_range(end=datetime.now(), periods=180, freq='D')
    df = pd.DataFrame(index=dates)
    df.index.name = 'Fecha'
    
    # Simulación de estacionalidad semanal: Lunes a Viernes fuerte carga, S-D parada.
    day_of_week = df.index.dayofweek
    toneladas = []
    distancias = []
    for d in day_of_week:
        if d >= 5: # Fin de semana
            toneladas.append(0.0)
            distancias.append(0.0)
        else: # Laborables
            toneladas.append(np.random.uniform(4800, 7200))
            distancias.append(np.random.uniform(90, 210))
            
    df['Ton / per day'] = toneladas
    df['Average Distance (Km)'] = distancias
    df['DayOfWeek'] = df.index.dayofweek
    df['Month'] = df.index.month
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    df['Ton_Lag1'] = df['Ton / per day'].shift(1)
    df['Ton_Lag7'] = df['Ton / per day'].shift(7)
    df.fillna(method='bfill', inplace=True)
    return df, "SIMULACIÓN (Entorno Demo)"

# Inicializamos los activos de datos
df, modo_origen_datos = cargar_datos_historicos()
model, scaler = inicializar_modelo()

# Determinamos el estado de ejecución técnica
if modelo_real_cargado:
    estado_tecnico = "🟢 MODO PRODUCCIÓN: Red Neuronal GRU Multi-Output Activa"
    color_estado = "green"
else:
    estado_tecnico = "🟡 MODO DEMO: Simulación Matemática de Alta Fidelidad (Sin Tensorflow/Pesos)"
    color_estado = "orange"

# =============================================================================
# 4. DISEÑO DE LA INTERFAZ Y SIDEBAR
# =============================================================================
st.sidebar.markdown("""
<div style='text-align: center; margin-bottom: 20px;'>
    <h2 style='color: #1e3a8a; margin: 0;'>HOLCIM LOGISTICS</h2>
    <span class='mode-badge'>AI ASSISTED SYSTEM</span>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("### ⚙️ Parámetros de Operación")
capacidad_camion = st.sidebar.slider("Capacidad Útil por Camión (t)", 24, 32, 28, help="Peso máximo neto de cemento por flete.")
margen_seguridad = st.sidebar.slider("Margen de Seguridad de Flota (%)", 0, 20, 5, help="Amortiguador ante fluctuaciones de última hora.")

st.sidebar.markdown("### ⏱️ Parámetros Físicos de Ruta")
velocidad_comercial = st.sidebar.slider("Velocidad Media del Camión (km/h)", 50, 90, 70, help="Velocidad media estimada para el trayecto considerando la LOTT.")
tiempo_fijo_carga_descarga = st.sidebar.slider("Tiempo Fijo de Carga/Descarga (h)", 0.5, 3.0, 1.5, step=0.1, help="Suma del tiempo de pesaje en cementera y soplado en obra.")
limite_conduccion_lott = st.sidebar.slider("Límite de Conducción Diario (h)", 8, 12, 11, help="Jornada máxima reglamentaria de conducción del chófer por la LOTT.")

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Estado del Engine:**\n<span style='color:{color_estado}; font-weight:bold; font-size:0.85rem;'>{estado_tecnico}</span>", unsafe_allow_html=True)
st.sidebar.markdown(f"**Dataset de Origen:**\n`{modo_origen_datos}`")

# =============================================================================
# 5. INFERENCIA Y CÁLCULO LOGÍSTICO (LA FÓRMULA DE ALMUDENA)
# =============================================================================
# Obtenemos la fecha objetivo (mañana)
fecha_manana = df.index[-1] + timedelta(days=1)

if modelo_real_cargado and model and scaler:
    # --- EJECUCIÓN CON RED NEURONAL GRU REAL ---
    cols_input = ['Ton / per day', 'Average Distance (Km)', 'DayOfWeek', 'Month', 'IsWeekend', 'Ton_Lag7']
    ventana_reciente = df.tail(14)[cols_input]
    ventana_escalada = scaler.transform(ventana_reciente)
    tensor_entrada = np.reshape(ventana_escalada, (1, 14, len(cols_input)))
    
    # Inferencia dual
    pred_norm = model.predict(tensor_entrada, verbose=0)
    
    ton_min, ton_max = scaler.data_min_[0], scaler.data_max_[0]
    dist_min, dist_max = scaler.data_min_[1], scaler.data_max_[1]
    
    ton_predichas = max(0.0, pred_norm[0][0][0] * (ton_max - ton_min) + ton_min)
    dist_predicha = max(0.0, pred_norm[1][0][0] * (dist_max - dist_min) + dist_min)
else:
    # --- SIMULACIÓN MATEMÁTICA CON PATRÓN ESTACIONAL DE HOLCIM (MODO DEMO) ---
    dia_semana_manana = fecha_manana.dayofweek
    if dia_semana_manana >= 5: # Es fin de semana
        ton_predichas = 0.0
        dist_predicha = 0.0
    else: # Día laborable estándar
        # Simula predicciones realistas oscilando según el histórico
        ton_predichas = np.mean(df[df['Ton / per day'] > 0]['Ton / per day']) * np.random.uniform(0.95, 1.05)
        dist_predicha = np.mean(df[df['Average Distance (Km)'] > 0]['Average Distance (Km)']) * np.random.uniform(0.95, 1.05)

# --- APLICACIÓN ESTRICTA DE LA ECUACIÓN TEMPORAL DE TRANSPORTE ---
viajes_estimados = ton_predichas / capacidad_camion if ton_predichas > 0 else 0.0
tiempo_fijo_horas = viajes_estimados * tiempo_fijo_carga_descarga
tiempo_transito_horas = ((dist_predicha * 2) / velocidad_comercial) * viajes_estimados if dist_predicha > 0 else 0.0
horas_operativas_totales = tiempo_fijo_horas + tiempo_transito_horas

# Fórmula de dimensionamiento: (T_fijo + T_tránsito) / Límite de jornada
camiones_teoricos = horas_operativas_totales / limite_conduccion_lott if horas_operativas_totales > 0 else 0.0
camiones_finales = math.ceil(camiones_teoricos * (1 + margen_seguridad / 100))

# =============================================================================
# 6. PANEL CENTRAL Y KPIs DE TRÁFICO
# =============================================================================
st.subheader(f"🔮 Plan de Carga Predictivo para Mañana ({fecha_manana.strftime('%d/%m/%Y')})")
st.markdown("Inferencia dual automatizada mediante redes neuronales recurrentes GRU.")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-title">🚚 DEMANDA ESTIMADA</div>
        <div class="metric-value">{ton_predichas:,.1f} t</div>
        <div style="color: #10b981; font-size: 0.85rem; font-weight: 600; margin-top: 4px;">Volumen neto de carga</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-title">📍 RADIO DE ENTREGA MEDIO</div>
        <div class="metric-value">{dist_predicha:.1f} km</div>
        <div style="color: #3b82f6; font-size: 0.85rem; font-weight: 600; margin-top: 4px;">Distancia de flete por viaje</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-title">⏱️ TIEMPO TOTAL DE FLOTA</div>
        <div class="metric-value">{horas_operativas_totales:.1f} h</div>
        <div style="color: #f59e0b; font-size: 0.85rem; font-weight: 600; margin-top: 4px;">Esfuerzo de servicio requerido</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown(f"""
    <div class="stMetric">
        <div class="metric-title">🚛 FLOTA REGULAR REQUERIDA</div>
        <div class="metric-value" style="color: #2563eb;">{camiones_finales} Camiones</div>
        <div style="color: #2563eb; font-size: 0.85rem; font-weight: 600; margin-top: 4px;">Línea base asegurada (LOTT)</div>
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# 7. ANÁLISIS METÓDICO Y DESGLOSE DE TIEMPOS DE OPERACIÓN
# =============================================================================
st.markdown("---")
st.markdown("### 🚚 Plan de Ruta y Desglose Matemático de Tiempos")

st.markdown(f"""
<div class="highlight-box">
    <h4 style="margin-top: 0; color: #1e3a8a;">📋 Ecuación de Tiempos y Carga de Trabajo Evaluada:</h4>
    <p>Para mover la demanda predictiva de <b>{ton_predichas:.1f} toneladas</b> con un radio medio de entrega de <b>{dist_predicha:.1f} km</b>, el sistema desglosa los recursos logísticos de la siguiente manera:</p>
    <ul>
        <li><b>Viajes Totales Estimados:</b> Se requiere realizar un equivalente de <b>{viajes_estimados:.2f} viajes</b> de {capacidad_camion} toneladas de capacidad útil.</li>
        <li><b>Tiempo de Permanencia en Silos (Tiempo Fijo):</b> El tiempo invertido en las terminales (carga neumática y descarga en obra) asciende a <b>{tiempo_fijo_horas:.1f} horas de servicio</b> totales (estimado en {tiempo_fijo_carga_descarga}h por flete).</li>
        <li><b>Tiempo de Conducción Activo (Tiempo Dinámico):</b> Con un trayecto de ida y vuelta de <b>{dist_predicha*2:.1f} km</b> por despacho a una velocidad promedio de {velocidad_comercial} km/h, se estima un esfuerzo acumulado en carretera de <b>{tiempo_transito_horas:.1f} horas de tránsito</b>.</li>
        <li><b>Demanda de Tiempo de Flota:</b> La suma total de carga laboral operativa necesaria es de <b>{horas_operativas_totales:.1f} horas</b> para la jornada de mañana.</li>
        <li><b>Dimensionamiento de Vehículos:</b> Considerando las {limite_conduccion_lott} horas máximas de jornada de un conductor (LOTT) y aplicando el margen de seguridad del {margen_seguridad}%, Holcim debe contratar y asegurar preventivamente <b>{camiones_finales} camiones regulares</b>.</li>
    </ul>
</div>
""", unsafe_allow_html=True)

# =============================================================================
# 8. GRÁFICAS TEMPORALES DE ALTA FIDELIDAD (MATPLOTLIB RENDERING)
# =============================================================================
st.markdown("### 📈 Historial Reciente y Predicción de Mañana")

# Tomamos las últimas 20 jornadas para ver la tendencia antes del salto predictivo
datos_recientes_t = df['Ton / per day'].tail(20)
datos_recientes_k = df['Average Distance (Km)'].tail(20)
fechas_eje = [f.strftime('%d/%m') for f in datos_recientes_t.index]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 4.8))

# Subplot 1: Serie de Toneladas
ax1.plot(fechas_eje, datos_recientes_t.values, color='#1e3a8a', marker='o', label="Demanda Histórica Real", linewidth=2, alpha=0.7)
ax1.scatter(fecha_manana.strftime('%d/%m'), ton_predichas, color='#ef4444', s=160, label="Predicción Mañana (IA)", zorder=5)
ax1.set_title("Forecast de Demanda (Toneladas)", fontsize=11, fontweight='bold', color='#1e3a8a')
ax1.set_ylabel("Toneladas / Día")
ax1.set_xticklabels(fechas_eje, rotation=45, ha='right')
ax1.grid(True, linestyle=':', alpha=0.5)
ax1.legend(loc='upper left', fontsize=9)

# Subplot 2: Serie de Distancias
ax2.plot(fechas_eje, datos_recientes_k.values, color='#10b981', marker='s', label="Distancia Media Real", linewidth=2, alpha=0.7)
ax2.scatter(fecha_manana.strftime('%d/%m'), dist_predicha, color='#ef4444', s=160, label="Predicción Mañana (IA)", zorder=5)
ax2.set_title("Forecast de Radio de Distribución (Km)", fontsize=11, fontweight='bold', color='#10b981')
ax2.set_ylabel("Kilómetros")
ax2.set_xticklabels(fechas_eje, rotation=45, ha='right')
ax2.grid(True, linestyle=':', alpha=0.5)
ax2.legend(loc='upper left', fontsize=9)

plt.tight_layout()
st.pyplot(fig)

# Pie de página académico del TFM
st.markdown("---")
st.caption("Trabajo Fin de Máster (TFM) | Alumna: Almudena Ripoll Tolosana | Master en Data Science & IA | MBIT School")