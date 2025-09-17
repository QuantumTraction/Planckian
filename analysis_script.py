
import pandas as pd, numpy as np
from scipy.stats import chi2, math
import matplotlib.pyplot as plt
from pathlib import Path

base = Path(__file__).resolve().parent

def fixed_effect(df):
    w = 1.0 / (df["se"]**2)
    mu = np.sum(w*df["Ccap"]) / np.sum(w)
    se_mu = (np.sum(w))**-0.5
    Q = np.sum(w*(df["Ccap"] - mu)**2)
    I2 = max(0.0, (Q - (len(df)-1)) / Q) if Q>0 else 0.0
    return mu, se_mu, Q, I2

def dersimonian_laird_tau2(df):
    w = 1.0 / (df["se"]**2)
    mu_fe = np.sum(w*df["Ccap"]) / np.sum(w)
    Q = np.sum(w*(df["Ccap"] - mu_fe)**2)
    dfree = len(df)-1
    C = np.sum(w) - (np.sum(w**2) / np.sum(w))
    tau2 = max(0.0, (Q - dfree) / C) if C>0 else 0.0
    return tau2

def random_effect(df, tau2):
    w_star = 1.0 / (df["se"]**2 + tau2)
    mu = np.sum(w_star*df["Ccap"]) / np.sum(w_star)
    se_mu = (np.sum(w_star))**-0.5
    return mu, se_mu

def egger_test(df):
    yi = df["Ccap"].values
    sei = df["se"].values
    precision = 1.0/sei
    std_norm_dev = (yi - 1.0)/sei
    X = np.vstack([np.ones_like(precision), precision]).T
    beta = np.linalg.lstsq(X, std_norm_dev, rcond=None)[0]
    residuals = std_norm_dev - X.dot(beta)
    s2 = np.sum(residuals**2) / (len(precision)-2)
    cov = s2 * np.linalg.inv(X.T.dot(X))
    se_intercept = math.sqrt(cov[0,0])
    t_stat = beta[0]/se_intercept if se_intercept>0 else np.nan
    try:
        from scipy import stats as sps
        p = 2*sps.t.sf(abs(t_stat), df=len(precision)-2)
    except Exception:
        import math as _m
        p = 2*(1-0.5*(1+_m.erf(abs(t_stat)/np.sqrt(2))))
    return beta[0], se_intercept, p

def main():
    df = pd.read_csv(base/"data_s1_minimal.csv")
    mu_fe, se_fe, Q, I2 = fixed_effect(df)
    tau2 = dersimonian_laird_tau2(df)
    mu_re, se_re = random_effect(df, tau2)
    med = float(np.median(df["Ccap"]))
    iqr_low, iqr_high = float(np.percentile(df["Ccap"], 25)), float(np.percentile(df["Ccap"], 75))
    beta0, se_b0, p_egger = egger_test(df)

    dfR = df.dropna(subset=["Rplane","Rplane_se"]).copy()
    if len(dfR):
        wR = 1.0/(dfR["Rplane_se"]**2)
        R_mu = float(np.sum(wR*dfR["Rplane"])/np.sum(wR))
        R_se = float((np.sum(wR))**-0.5)
    else:
        R_mu, R_se = (float('nan'), float('nan'))

    stats_tex = rf"""\newcommand{{\MedC}}{{{med:.2f}}}
\newcommand{{\IQRlow}}{{{iqr_low:.2f}}}
\newcommand{{\IQRhigh}}{{{iqr_high:.2f}}}
\newcommand{{\CFE}}{{{mu_fe:.2f}}}
\newcommand{{\SEFE}}{{{se_fe:.2f}}}
\newcommand{{\CRE}}{{{mu_re:.2f}}}
\newcommand{{\SERE}}{{{se_re:.2f}}}
\newcommand{{\IIsq}}{{{int(round(I2*100))}\%}}
\newcommand{{\RplaneMean}}{{{R_mu:.2f}}}
\newcommand{{\RplaneCI}}{{\pm {R_se:.2f}}}
\newcommand{{\EggerInt}}{{{beta0:.2f}}}
\newcommand{{\EggerIntSE}}{{{se_b0:.2f}}}
\newcommand{{\EggerP}}{{{p_egger:.2g}}}
"""
    (base/"stats.tex").write_text(stats_tex)

    # regenerate figures
    import matplotlib.pyplot as plt
    plt.figure()
    for fam, sub in df.groupby("family"):
        plt.errorbar(sub["Ccap"], 1.0/ sub["se"], fmt='o', label=fam)
    plt.axvline(1.0, linestyle='--')
    plt.xlabel(r"$\mathcal{C}$"); plt.ylabel("precision (1/SE)")
    plt.title("Funnel-like scatter"); plt.legend(fontsize=6); plt.tight_layout()
    plt.savefig(base/"fig_funnel.pdf"); plt.close()

    plt.figure()
    y = np.arange(len(df))[::-1]
    plt.errorbar(df["Ccap"], y, xerr=df["se"], fmt='o', capsize=3)
    plt.axvline(1.0, linestyle='--')
    plt.yticks(y, df["study_id"])
    plt.xlabel(r"$\mathcal{C}$ (mean $\pm$ SE)")
    plt.title("Forest-style plot"); plt.tight_layout()
    plt.savefig(base/"fig_forest_Ccap.pdf"); plt.close()

    if len(dfR):
        plt.figure()
        x = np.arange(len(dfR))
        plt.errorbar(x, dfR["Rplane"], yerr=dfR["Rplane_se"], fmt='o')
        plt.axhline(1.0, linestyle='--')
        plt.xticks(x, dfR["study_id"], rotation=45, ha='right')
        plt.ylabel(r"$R=(A_1 T_F)/(h/2e^2)$"); plt.title("Per-plane cuprate ratio R")
        plt.tight_layout(); plt.savefig(base/"fig_cuprate_R.pdf"); plt.close()

    print("Wrote stats.tex and regenerated figures.")

if __name__ == "__main__":
    main()
