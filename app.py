import streamlit as st
import math
from scipy.stats import binom, poisson, geom, hypergeom, norm, expon, uniform

st.set_page_config(page_title="Proba Universite", page_icon="🎲")
st.title("🎲 Calculateur de Probabilités - Université")
st.write("Entre tes valeurs, l'appli calcule et montre le détail.")

menu = st.sidebar.selectbox("Choisir le calcul :", [
    "Probabilité simple",
    "Probabilité conditionnelle",
    "Formule de Bayes",
    "Loi Binomiale",
    "Loi de Poisson",
    "Loi Géométrique",
    "Loi Hypergéométrique",
    "Loi Normale",
    "Loi Exponentielle",
    "Loi Uniforme"
])

if menu == "Probabilité simple":
    st.header("Probabilité simple")
    st.latex(r"P = \frac{Cas\ favorables}{Cas\ totaux}")
    fav = st.number_input("Cas favorables", min_value=0, value=6)
    tot = st.number_input("Cas totaux (Omega)", min_value=1, value=36)
    if st.button("Calculer"):
        p = fav / tot
        st.success(f"P = {fav} / {tot} = {p:.4f} soit {p*100:.2f} %")
        st.info("Exemple : 2 dés, somme = 7 -> 6 cas sur 36 = 1/6 = 0.1667")

elif menu == "Probabilité conditionnelle":
    st.header("Probabilité conditionnelle")
    st.latex(r"P(A|B) = \frac{P(A \cap B)}{P(B)}")
    pab = st.number_input("P(A inter B)", min_value=0.0, max_value=1.0, value=0.2)
    pb = st.number_input("P(B)", min_value=0.01, max_value=1.0, value=0.5)
    if st.button("Calculer"):
        st.success(f"P(A|B) = {pab} / {pb} = {pab/pb:.4f}")

elif menu == "Formule de Bayes":
    st.header("Formule de Bayes")
    st.latex(r"P(A|B) = \frac{P(B|A) \times P(A)}{P(B)}")
    pba = st.number_input("P(B|A)", min_value=0.0, max_value=1.0, value=0.8)
    pa = st.number_input("P(A)", min_value=0.0, max_value=1.0, value=0.3)
    pb2 = st.number_input("P(B)", min_value=0.01, max_value=1.0, value=0.4)
    if st.button("Calculer"):
        st.success(f"P(A|B) = {pba} x {pa} / {pb2} = {pba*pa/pb2:.4f}")

elif menu == "Loi Binomiale":
    st.header("Loi Binomiale - B(n, p)")
    st.latex(r"P(X=k) = C(n,k) \times p^k \times (1-p)^{n-k}")
    n = st.number_input("n (nombre d'essais)", min_value=1, value=10)
    p = st.number_input("p (probabilité de succès)", min_value=0.0, max_value=1.0, value=0.5)
    k = st.number_input("k (nombre de succès voulu)", min_value=0, value=5)
    if st.button("Calculer"):
        proba = binom.pmf(k, n, p)
        st.success(f"P(X = {k}) = {proba:.4f} soit {proba*100:.2f} %")
        st.write(f"E(X) = n x p = {n*p}")
        st.write(f"V(X) = n x p x (1-p) = {n*p*(1-p):.2f}")

elif menu == "Loi de Poisson":
    st.header("Loi de Poisson - P(lambda)")
    lam = st.number_input("lambda (moyenne)", min_value=0.1, value=3.0)
    k2 = st.number_input("k (nombre d'événements)", min_value=0, value=2)
    if st.button("Calculer"):
        proba = poisson.pmf(k2, lam)
        st.success(f"P(X = {k2}) = {proba:.4f}")
        st.write(f"E(X) = lambda = {lam}, V(X) = lambda = {lam}")

elif menu == "Loi Géométrique":
    st.header("Loi Géométrique")
    p3 = st.number_input("p", min_value=0.01, max_value=1.0, value=0.3)
    k3 = st.number_input("k (rang du 1er succès)", min_value=1, value=3)
    if st.button("Calculer"):
        proba = geom.pmf(k3, p3)
        st.success(f"P(X = {k3}) = {proba:.4f}")
        st.write(f"E(X) = 1/p = {1/p3:.2f}")

elif menu == "Loi Hypergéométrique":
    st.header("Tirage sans remise")
    N = st.number_input("N (population totale)", min_value=1, value=20)
    K = st.number_input("K (succès dans population)", min_value=0, value=7)
    n2 = st.number_input("n (taille tirage)", min_value=1, value=5)
    k4 = st.number_input("k (succès voulus)", min_value=0, value=2)
    if st.button("Calculer"):
        proba = hypergeom.pmf(k4, N, K, n2)
        st.success(f"P(X = {k4}) = {proba:.4f}")

elif menu == "Loi Normale":
    st.header("Loi Normale - N(mu, sigma)")
    mu = st.number_input("mu (moyenne)", value=0.0)
    sigma = st.number_input("sigma (écart-type)", min_value=0.1, value=1.0)
    x = st.number_input("x (valeur)", value=1.0)
    choix = st.radio("Que veux-tu ?", ["P(X <= x)", "P(X >= x)", "P(a <= X <= b)"])
    if choix == "P(a <= X <= b)":
        a = st.number_input("a", value=0.0)
        b = st.number_input("b", value=1.0)
        if st.button("Calculer"):
            proba = norm.cdf(b, mu, sigma) - norm.cdf(a, mu, sigma)
            st.success(f"P({a} <= X <= {b}) = {proba:.4f}")
    else:
        if st.button("Calculer"):
            if choix == "P(X <= x)":
                proba = norm.cdf(x, mu, sigma)
            else:
                proba = 1 - norm.cdf(x, mu, sigma)
            st.success(f"{choix} = {proba:.4f}")

elif menu == "Loi Exponentielle":
    st.header("Loi Exponentielle")
    lam2 = st.number_input("lambda", min_value=0.1, value=0.5)
    x2 = st.number_input("x (temps)", min_value=0.0, value=2.0)
    if st.button("Calculer"):
        proba = 1 - math.exp(-lam2 * x2)
        st.success(f"P(X <= {x2}) = 1 - e^(-{lam2} x {x2}) = {proba:.4f}")
        st.write(f"E(X) = 1/lambda = {1/lam2:.2f}")

elif menu == "Loi Uniforme":
    st.header("Loi Uniforme [a, b]")
    a2 = st.number_input("a (min)", value=0.0)
    b2 = st.number_input("b (max)", value=10.0)
    x3 = st.number_input("x", value=5.0)
    if st.button("Calculer"):
        if a2 <= x3 <= b2:
            proba = (x3 - a2) / (b2 - a2)
            st.success(f"P(X <= {x3}) = {proba:.4f}")
        else:
            st.error("x doit être entre a et b")
