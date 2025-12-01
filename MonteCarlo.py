# Importar librerias necesarias
import math
import random
from dataclasses import dataclass
from typing import List

import pandas as pd
import streamlit as st


# 1. Definición de funciones f(x)

class Function:
    def evaluate(self, x: float) -> float:
        raise NotImplementedError("Este método debe implementarse en una subclase.")


class FunctionA(Function):
    """
    Implementación de:
        f(x) = 1 / (e^x + e^{-x})
    Una función suave, acotada y simétrica.
    """

    def evaluate(self, x: float) -> float:
        # Calculamos e^x y e^{-x}
        ex = math.exp(x)
        emx = math.exp(-x)
        return 1.0 / (ex + emx)


class FunctionB(Function):
    """
    Implementación de:
        f(x) = 2 / (e^x + e^{-x})
    Es el doble de FunctionA.
    """

    def evaluate(self, x: float) -> float:
        ex = math.exp(x)
        emx = math.exp(-x)
        return 2.0 / (ex + emx)

# MonteCarlo

@dataclass
class MCResult:
    """
    Estructura para guardar todos los resultados
    del método de Montecarlo.
    """
    samples: List[float]          # valores aleatorios x(i)
    heights: List[float]          # f(x(i))
    areas: List[float]            # áreas aportadas por cada muestra
    integral_estimate: float      # estimación final de la integral


class MonteCarloIntegrator:
    """
    Implementa el método de Montecarlo para aproximar:
        ∫ f(x) dx en [a, b]
    La fórmula usada es:
        I ≈ (b - a) * promedio(f(x_i))
    """

    def __init__(self, func: Function, a: float, b: float, n: int, seed: int | None = None):
        """
        Constructor del integrador.
        Recibe:
        - func: una clase FunctionA o FunctionB
        - a, b: intervalo de integración
        - n: número de réplicas (tamaño de muestra)
        - seed: semilla opcional para reproducibilidad
        """
        self.func = func
        self.a = a
        self.b = b
        self.n = n

        # Semilla de números aleatorios (si se proporciona)
        if seed is not None:
            random.seed(seed)

    def run(self) -> MCResult:
        """
        Se devuelve:
        - x_i aleatorios
        - f(x(i))
        - áreas estimadas
        - integral total
        """
        samples: List[float] = []
        heights: List[float] = []
        areas: List[float] = []

        sum_heights = 0.0
        # Cada rectángulo tiene ancho (b-a)/n
        width = (self.b - self.a) / float(self.n)

        for _ in range(self.n):
            # 1) Generar x(i) uniformemente en [a, b]
            x_i = random.uniform(self.a, self.b)

            # 2) Calcular altura f(x(i))
            h_i = self.func.evaluate(x_i)

            # 3) Calcular área 
            area_i = h_i * width

            samples.append(x_i)
            heights.append(h_i)
            areas.append(area_i)

            sum_heights += h_i

        # Fórmula final: I ≈ (b - a) * (promedio de f(x_i))
        integral_estimate = (self.b - self.a) * (sum_heights / float(self.n))

        return MCResult(
            samples=samples,
            heights=heights,
            areas=areas,
            integral_estimate=integral_estimate,
        )

# Implementación de una interfaz usando Streamlit

def main():
    st.title("Estimación de Integrales por Monte Carlo")
    st.write(
        """
        Se implementa el **método de Montecarlo** para aproximar integrales.

        Las funciones disponibles son:

        - **f₁(x) = 1 / (eˣ + e⁻ˣ)**
        - **f₂(x) = 2 / (eˣ + e⁻ˣ)**

        El algoritmo utiliza valores aleatorios **X ~ U(a, b)** para estimar el área bajo la curva:
        """
    )

    st.latex(r"\hat{I} = \frac{b-a}{n}\sum_{i=1}^{n} f(X_i)")

    # Selección de función
    func_option = st.selectbox(
        "Selecciona la función f(x):",
        options=["f₁(x) = 1 / (e^x + e^{-x})", "f₂(x) = 2 / (e^x + e^{-x})"]
    )

    if func_option.startswith("f₁"):
        func = FunctionA()
    else:
        func = FunctionB()

    # Parámetros
    st.subheader("Parámetros de la simulación")

    col1, col2 = st.columns(2)
    with col1:
        a = st.number_input("Límite inferior a", value=-6.0, step=0.5)
    with col2:
        b = st.number_input("Límite superior b", value=6.0, step=0.5)

    n = st.number_input(
        "Tamaño de la muestra n (réplicas)",
        value=1000,
        min_value=1,
        step=100
    )

    seed_text = st.text_input(
        "Semilla (opcional, deja vacío para aleatoria):",
        value="42"
    )

    # Convertimos la semilla si es válida
    if seed_text.strip() == "":
        seed = None
    else:
        try:
            seed = int(seed_text)
        except ValueError:
            st.warning("La semilla debe ser un entero. Se usará semilla aleatoria.")
            seed = None

    # Ejecución del método Montecarlo
    if st.button("Ejecutar simulación"):
        if a >= b:
            st.error("Error: se requiere que a < b.")
            return

        # Crear integrador y ejecutar
        integrator = MonteCarloIntegrator(func, a, b, n, seed)
        result = integrator.run()

        # Resultados
        st.subheader("Resultados de la simulación")
        st.write(f"**Estimación de la integral:** `{result.integral_estimate:.6f}`")
        st.write(f"Intervalo usado: [{a}, {b}]")
        st.write(f"Número de réplicas: {n}")

        # Crear DataFrame para tabular datos
        df = pd.DataFrame({
            "x_i": result.samples,
            "f(x_i)": result.heights,
            "área_i": result.areas
        })

        st.markdown("### Tabla de valores generados")
        st.dataframe(df.head(50))   # Se muestran las primeras 50 filas

        # Gráfica de f(x(i))
        st.markdown("### Gráfica de las alturas f(xᵢ)")
        st.line_chart(df["f(x_i)"])

        st.info(
            """
            - Cada x(i) es un valor aleatorio uniforme en [a, b].
            - f(x(i)) es la evaluación de la función en ese punto.
            - Cada `área(i)` es el aporte individual al área total.
            - La suma de todas las área(i) aproxima la integral buscada.
            """
        )

if __name__ == "__main__":
    main()