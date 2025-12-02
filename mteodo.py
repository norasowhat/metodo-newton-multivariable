import math


def norma2(vector):
    suma = 0.0
    for componente in vector:
        suma += componente * componente
    return math.sqrt(suma)


def resolver_sistema_lineal(matriz_A, vector_b):
    """
    Resuelve A x = b con eliminación Gaussiana simple.
    matriz_A: lista de listas (n x n)
    vector_b: lista (n)
    """
    n = len(matriz_A)

    # Matriz aumentada [A | b]
    M = []
    for i in range(n):
        fila = []
        for j in range(n):
            fila.append(matriz_A[i][j])
        fila.append(vector_b[i])
        M.append(fila)

    # Eliminación hacia adelante
    for k in range(n):
        # Búsqueda de pivote (máximo en columna k)
        pivote = k
        for i in range(k + 1, n):
            if abs(M[i][k]) > abs(M[pivote][k]):
                pivote = i

        if abs(M[pivote][k]) < 1e-14:
            raise ValueError("El sistema parece ser singular o casi singular.")

        # Intercambio de filas si hace falta
        if pivote != k:
            M[k], M[pivote] = M[pivote], M[k]

        # Eliminación
        for i in range(k + 1, n):
            factor = M[i][k] / M[k][k]
            for j in range(k, n + 1):
                M[i][j] = M[i][j] - factor * M[k][j]

    # Sustitución hacia atrás
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        suma = 0.0
        for j in range(i + 1, n):
            suma += M[i][j] * x[j]
        x[i] = (M[i][n] - suma) / M[i][i]

    return x


def newton_multivariable(funcion_F, jacobiano_F, x_inicial,
                         tolerancia=1e-6, max_iteraciones=30):
    x_actual = list(x_inicial)
    historial_iteraciones = []

    for iteracion in range(max_iteraciones):
        valor_F = funcion_F(x_actual)
        norma_residuo = norma2(valor_F)

        historial_iteraciones.append((iteracion, x_actual[:], norma_residuo))

        if norma_residuo < tolerancia:
            break

        matriz_J = jacobiano_F(x_actual)

        # Resolvemos J(x_k) * incremento = -F(x_k)
        lado_derecho = []
        for componente in valor_F:
            lado_derecho.append(-componente)

        incremento = resolver_sistema_lineal(matriz_J, lado_derecho)

        # x_{k+1} = x_k + incremento
        for i in range(len(x_actual)):
            x_actual[i] = x_actual[i] + incremento[i]

    return x_actual, historial_iteraciones


def F_sistema1(punto):
    x = punto[0]
    y = punto[1]
    ecuacion1 = x * x + y * y - 4.0
    ecuacion2 = math.exp(x) + y - 1.0
    return [ecuacion1, ecuacion2]


def J_sistema1(punto):
    x = punto[0]
    y = punto[1]
    j11 = 2.0 * x
    j12 = 2.0 * y
    j21 = math.exp(x)
    j22 = 1.0
    return [
        [j11, j12],
        [j21, j22]
    ]


def ejemplo_sistema1():
    punto_inicial = [1.5, -1.0]
    solucion_final, historial = newton_multivariable(
        F_sistema1, J_sistema1, punto_inicial
    )

    print("Solución aproximada:", solucion_final)
    print("\nk\t x\t\t y\t\t ||F(x)||")
    for iteracion, punto, norma_residuo in historial:
        print(f"{iteracion}\t {punto[0]: .6f}\t {punto[1]: .6f}\t {norma_residuo: .6e}")


def estudio_estabilidad():
    puntos_prueba = [
        [1.5, -1.0],
        [0.0, -1.0],
        [-2.0, 1.0]
    ]

    for punto_inicial in puntos_prueba:
        solucion, historial = newton_multivariable(
            F_sistema1, J_sistema1, punto_inicial
        )
        print("\nPunto inicial:", punto_inicial)
        print("Solución:", solucion)
        print("Iteraciones:", len(historial))


if __name__ == "__main__":
    ejemplo_sistema1()
    # estudio_estabilidad()