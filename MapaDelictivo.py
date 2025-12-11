import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from scipy.stats import gaussian_kde
from sklearn.svm import SVR


# KDE 1D: histograma + KDE base + KDE adaptativo
def kde_1d(data, titulo, bins=20):
    data = np.asarray(data)

    # KDE base
    kde_base = gaussian_kde(data)
    x_grid = np.linspace(data.min(), data.max(), 500)
    y_base = kde_base(x_grid)

    # KDE adaptativo
    kde0 = gaussian_kde(data)
    f0 = kde0(data)
    g = np.exp(np.mean(np.log(f0)))
    lam = np.sqrt(g / f0)
    h = kde0.factor * data.std()

    y_adapt = np.zeros_like(x_grid)
    for xi, li in zip(data, lam):
        y_adapt += np.exp(-0.5*((x_grid - xi)/(h*li))**2) / (h*li)
    y_adapt /= (np.sqrt(2*np.pi) * len(data))

    # Gráfica combinada
    plt.figure(figsize=(10,5))
    plt.hist(data, bins=bins, density=True, alpha=0.3, label="Histograma")
    plt.plot(x_grid, y_base, "b-", linewidth=2, label="KDE Base")
    plt.plot(x_grid, y_adapt, "r--", linewidth=2, label="KDE Adaptativo")
    plt.title(titulo)
    plt.legend()
    plt.show()



# KDE 2D Adaptativo utilizado como subrutina
def kde2d_adaptivo_abramson(x, y, grid_x=150, grid_y=200):

    data = np.vstack([x, y])
    kde0 = gaussian_kde(data)
    f0 = kde0(data)

    g = np.exp(np.mean(np.log(f0)))
    lam = np.sqrt(g / f0)

    x_grid = np.linspace(x.min(), x.max(), grid_x)
    y_grid = np.linspace(y.min(), y.max(), grid_y)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = np.zeros_like(X)

    for xi, yi, li in zip(x, y, lam):
        h = kde0.factor * li
        dx = (X - xi) / h
        dy = (Y - yi) / h
        Z += np.exp(-0.5*(dx**2 + dy**2)) / (2*np.pi*h**2)

    return X, Y, Z / len(x)



# KDE 2D general: genera base y adaptativo en paralelo
def kde_2d(x, y, titulo=""):

    # KDE base
    kde = gaussian_kde(np.vstack([x, y]))
    Xb, Yb = np.meshgrid(
        np.linspace(x.min(), x.max(), 200),
        np.linspace(y.min(), y.max(), 200)
    )
    Zb = kde(np.vstack([Xb.ravel(), Yb.ravel()])).reshape(Xb.shape)

    # KDE adaptativo
    Xa, Ya, Za = kde2d_adaptivo_abramson(x, y)

    # Subplots comparativos
    fig, axes = plt.subplots(1, 2, figsize=(14,6))

    im1 = axes[0].contourf(Yb, Xb, Zb, levels=30, cmap="viridis")
    axes[0].set_title("KDE 2D Base")
    axes[0].set_xlabel("Tiempo")
    axes[0].set_ylabel("Conteo")
    fig.colorbar(im1, ax=axes[0])

    im2 = axes[1].contourf(Ya, Xa, Za, levels=30, cmap="inferno")
    axes[1].set_title("KDE 2D Adaptativo")
    axes[1].set_xlabel("Tiempo")
    axes[1].set_ylabel("Conteo")
    fig.colorbar(im2, ax=axes[1])

    fig.suptitle(titulo, fontsize=14)
    plt.tight_layout()
    plt.show()



# Modelos temporales: Regresión Lineal vs SVR
def modelos_temporales(df_sub, titulo=""):

    # Construcción de serie temporal agregada por mes
    serie = df_sub.groupby("tiempo")["conteo"].sum().reset_index()

    X = serie[["tiempo"]].values
    y = serie["conteo"].values

    # Split temporal (sin mezclar)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Entrenamiento de modelos
    lin = LinearRegression().fit(X_train, y_train)
    y_pred_lin = lin.predict(X_test)

    svr_model = SVR(kernel="rbf", C=100, gamma=0.1, epsilon=5).fit(X_train, y_train)
    y_pred_svr = svr_model.predict(X_test)

    # Métricas
    print(f"   MODELOS TEMPORALES — {titulo}")
    print("\nREGRESIÓN LINEAL")
    print("MAE (mean absolute error):", mean_absolute_error(y_test, y_pred_lin))
    print("MSE (mean squared error):", mean_squared_error(y_test, y_pred_lin))
    print("\nSVR")
    print("MAE (mean absolute error):", mean_absolute_error(y_test, y_pred_svr))
    print("MSE (mean squared error):", mean_squared_error(y_test, y_pred_svr))

    # Gráfica comparativa
    plt.figure(figsize=(10,5))
    plt.plot(X_train, y_train, "bo-", label="Entrenamiento")
    plt.plot(X_test, y_test, "ro-", label="Real (Test)")
    plt.plot(X_test, y_pred_lin, "g--", label="Regresión Lineal")
    plt.plot(X_test, y_pred_svr, "m--", label="SVR")
    plt.xlabel("Tiempo (mes continuidad)")
    plt.ylabel("Conteo total")
    plt.title(f"Predicción de tendencia temporal — {titulo}")
    plt.legend()
    plt.show()



def menu():
    print("\n=== MAPA DELICTIVO CDMX ===")
    print("1. KDE 1D (conteo total)")
    print("2. KDE 1D por alcaldía")
    print("3. KDE 1D por delito")
    print("4. KDE 2D (conteo total vs tiempo)")
    print("5. KDE 2D por alcaldía (conteo vs tiempo)")
    print("6. KDE 2D por delito (conteo vs tiempo)")
    print("7. Modelos temporales globales")
    print("8. Modelos temporales por alcaldía")
    print("9. Modelos temporales por delito")
    print("0. Salir\n")



def mapa_delictivo():

    alcaldias = sorted(df["alcaldia"].unique())
    delitos = sorted(df["delito"].unique())

    while True:
        menu()
        op = input("Selecciona opción: ")

        if op == "0":
            print("Saliendo...")
            break

        elif op == "1":
            kde_1d(df["conteo"], "KDE 1D — Conteo total")

        elif op == "2":
            print("\nALCALDÍAS:")
            for i, a in enumerate(alcaldias):
                print(i+1, a)
            idx = int(input("Selecciona: ")) - 1
            if idx not in range(len(alcaldias)):
                print("Índice inválido.")
                continue
            alc = alcaldias[idx]
            kde_1d(df[df["alcaldia"] == alc]["conteo"], f"KDE 1D — Conteo en {alc}")

        elif op == "3":
            print("\nDELITOS:")
            for i, d in enumerate(delitos):
                print(i+1, d)
            idx = int(input("Selecciona: ")) - 1
            if idx not in range(len(delitos)):
                print("Índice inválido.")
                continue
            del_nombre = delitos[idx]
            kde_1d(df[df["delito"] == del_nombre]["conteo"], f"KDE 1D — Conteo para {del_nombre}")

        elif op == "4":
            kde_2d(df["conteo"], df["tiempo"], "KDE 2D — Conteo vs Tiempo (global)")

        elif op == "5":
            print("\nALCALDÍAS:")
            for i, a in enumerate(alcaldias):
                print(i+1, a)
            idx = int(input("Selecciona: ")) - 1
            if idx not in range(len(alcaldias)):
                print("Índice inválido.")
                continue
            alc = alcaldias[idx]
            sub = df[df["alcaldia"] == alc]
            kde_2d(sub["conteo"], sub["tiempo"], f"KDE 2D — Conteo vs Tiempo en {alc}")

        elif op == "6":
            print("\nDELITOS:")
            for i, d in enumerate(delitos):
                print(i+1, d)
            idx = int(input("Selecciona: ")) - 1
            if idx not in range(len(delitos)):
                print("Índice inválido.")
                continue
            del_nombre = delitos[idx]
            sub = df[df["delito"] == del_nombre]
            kde_2d(sub["conteo"], sub["tiempo"], f"KDE 2D — Conteo vs Tiempo para {del_nombre}")

        elif op == "7":
            modelos_temporales(df, titulo="Global")

        elif op == "8":
            print("\nALCALDÍAS:")
            for i, a in enumerate(alcaldias):
                print(i+1, a)
            idx = int(input("Selecciona: ")) - 1
            if idx not in range(len(alcaldias)):
                print("Índice inválido.")
                continue
            alc = alcaldias[idx]
            modelos_temporales(df[df["alcaldia"] == alc], titulo=alc)

        elif op == "9":
            print("\nDELITOS:")
            for i, d in enumerate(delitos):
                print(i+1, d)
            idx = int(input("Selecciona: ")) - 1
            if idx not in range(len(delitos)):
                print("Índice inválido.")
                continue
            del_nombre = delitos[idx]
            modelos_temporales(df[df["delito"] == del_nombre], titulo=del_nombre)

        else:
            print("Opción inválida.")

def instrucciones():
    print("\n========================================================")
    print("          M A P A   D E L I C T I V O   C D M X")
    print("========================================================\n")

    print("INSTRUCCIONES GENERALES\n")
    print("Este sistema permite analizar la incidencia delictiva en la CDMX\n"
          "mediante KDE (base y adaptativo), regresión lineal y SVR.\n")

    print("--------------------------------------------------------")
    print("SOBRE LA REPRESENTACIÓN DEL TIEMPO")
    print("--------------------------------------------------------")
    print("• La variable 'tiempo' NO usa fechas reales.")
    print("• Cada mes se convierte en un número continuo creciente:")
    print("      tiempo = (año * 12 + mes) - constante")
    print("• Ejemplo:")
    print("      Enero 2022  →  1")
    print("      Febrero 2022 → 2")
    print("      ...")
    print("\nEsto permite usar KDE y modelos temporales sin romper el orden.\n")

    print("--------------------------------------------------------")
    print("SOBRE LA SIMBOLOGÍA DE ALCALDÍAS (alc_code)")
    print("--------------------------------------------------------")
    print("Cada alcaldía tiene un código interno numérico (alc_code).\n"
          "Estos códigos SON SOLO PARA PROCESAMIENTO y NO representan\n"
          "distancias reales. Por eso NO se usa alc_code como eje\n"
          "en el KDE 2D adaptativo.\n")

    print("--------------------------------------------------------")
    print("SOBRE LA SIMBOLOGÍA DE TIPOS DE DELITO (delito_code)")
    print("--------------------------------------------------------")
    print("Cada tipo de delito se convierte a un entero (delito_code)\n"
          "para permitir filtrado eficiente.\n"
          "Pero, igual que con alc_code, NO se usan estos códigos como\n"
          "variables continuas porque no representan magnitudes.\n"
          "Por ello, solo se emplean para FILTRAR, no para KDE 2D.\n")

    print("--------------------------------------------------------")
    print("KDE 1D Y KDE 2D — BASE Y ADAPTATIVO")
    print("--------------------------------------------------------")
    print("• KDE Base: usa un ancho de banda fijo.")
    print("• KDE Adaptativo (Abramson): ajusta el ancho de banda punto a punto\n"
          "  según la densidad local.\n")
    print("• En este sistema SIEMPRE se grafican AMBOS para comparar:\n"
          "      - Líneas azul y roja (1D)\n"
          "      - Subplots lado a lado (2D)\n")
    print("\nEl histograma representa la distribución empírica.\n")

    print("--------------------------------------------------------")
    print("MODELOS TEMPORALES (Regresión Lineal y SVR)")
    print("--------------------------------------------------------")
    print("• Se agrupa la incidencia por mes (tiempo).")
    print("• Se entrena con el 80% inicial de los datos (TRAIN) y se prueba\n"
          "  con el resto (TEST).")
    print("• Se grafican:")
    print("      - Datos de entrenamiento    → azul")
    print("      - Datos reales de prueba    → rojo")
    print("      - Regresión lineal (pred.)  → verde")
    print("      - SVR (pred.)               → magenta\n")
    
    print("Interpretación:")
    print("   Si SVR sigue mejor la curva real que la regresión lineal,\n"
          "   significa que el comportamiento delictivo no es lineal.\n")



if __name__ == "__main__":
    df = pd.read_csv("incidencia_cdmx_2022_2025.csv")
    df = df[df["alcaldia"] != "NO SE ESPECIFICA"]
    df["tiempo"] = df["anio"] * 12 + df["mes"]
    df["tiempo"] -= df["tiempo"].min() - 1

    instrucciones()
    mapa_delictivo()
