# TFM: Redes Neuronales GRU Multi-Output para la Optimización Logística

Prototipo analítico y Dashboard interactivo para la predicción diaria de demanda (Toneladas) y variables geográficas (Kilómetros) aplicado a la flota de distribución de Holcim.

## 📁 Estructura del Proyecto
* `.streamlit/`: Configuración estética de la interfaz de usuario.
* `data/`: Datos históricos de pedidos.
* `models/`: Modelos entrenados en formato binario e h5.
* `src/`: Scripts ejecutables para la validación de las hipótesis científicas H1, H2, H3 y H4.
* `app.py`: Servidor web del Dashboard interactivo.

## 🚀 Instalación Rápida
1. Crear entorno virtual: `python -m venv tfm_env`
2. Activar: `tfm_env\Scripts\activate` (Windows) o `source tfm_env/bin/activate` (Linux/Mac)
3. Instalar paquetes: `pip install -r requirements.txt`
4. Lanzar Dashboard: `streamlit run app.py`
