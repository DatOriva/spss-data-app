import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats

def cronbach_alpha(df):
    k = df.shape[1]
    if k <= 1: return np.nan
    variances = df.var(ddof=1)
    total_var = df.sum(axis=1).var(ddof=1)
    if total_var == 0: return 0
    alpha = (k / (k - 1)) * (1 - variances.sum() / total_var)
    return round(alpha, 4)

def run_regression(df_mean, indep_vars, dep_var):
    X_std = (df_mean[indep_vars] - df_mean[indep_vars].mean()) / df_mean[indep_vars].std()
    Y_std = (df_mean[dep_var] - df_mean[dep_var].mean()) / df_mean[dep_var].std()
    X_std = sm.add_constant(X_std) 
    model = sm.OLS(Y_std, X_std).fit()
    
    r2 = round(model.rsquared, 3)
    adj_r2 = round(model.rsquared_adj, 3)
    
    reg_results = []
    for v in indep_vars:
        reg_results.append({
            "Biến": v, 
            "Beta (Chuẩn hóa)": round(model.params[v], 3), 
            "Sig.": round(model.pvalues[v], 4), 
            "Kết quả": "✅ Đạt" if model.pvalues[v] < 0.05 else "❌ Loại"
        })
    return r2, adj_r2, reg_results

def run_anova(df_final, df_mean, demo_cols, dep_var):
    anova_results = []
    for d_var in demo_cols:
        groups = df_final[d_var].unique()
        group_data = [df_mean[df_mean[d_var] == g][dep_var].dropna() for g in groups]
        if len(group_data) > 1:
            f_stat, p_val = stats.f_oneway(*group_data)
            anova_results.append({
                "Nhân Khẩu": d_var, 
                "Test": "T-Test" if len(groups)==2 else "ANOVA", 
                "Sig.": round(p_val, 4), 
                "Kết luận": "✨ CÓ KHÁC BIỆT" if p_val < 0.05 else "Không"
            })
    return anova_results