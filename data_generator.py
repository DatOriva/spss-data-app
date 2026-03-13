import pandas as pd
import numpy as np
import random

def generate_demographics_simple(N, demo_dict):
    df_demo = pd.DataFrame(index=range(N))
    for var_name, num_cats in demo_dict.items():    
        if num_cats < 1: num_cats = 1
        raw_pcts = [random.uniform(20, 80) for _ in range(num_cats)]
        normalized_pcts = [p / sum(raw_pcts) for p in raw_pcts]
        exact_counts = [int(round(p * N)) for p in normalized_pcts]
        
        diff = N - sum(exact_counts)
        if diff != 0: exact_counts[exact_counts.index(max(exact_counts))] += diff
            
        labels = []
        for i, count in enumerate(exact_counts):
            labels.extend([i + 1] * count)
            
        random.shuffle(labels) 
        df_demo[var_name] = labels
    return df_demo

def generate_continuous_data(N, construct_items, model_paths, indep_vars, alpha_targets):
    latent_vars = {}
    # Giảm nhiễu dùng chung để bảo vệ trật tự Beta được rõ nét hơn
    shared_variance = np.random.normal(0, 0.1, N)
    
    for var in indep_vars:
        latent_vars[var] = np.random.normal(0, 1, N) + shared_variance

    paths_to_resolve = {k: v.copy() for k, v in model_paths.items()}
    while paths_to_resolve:
        resolved_this_round = False
        for dep_var, predictors in list(paths_to_resolve.items()):
            if all(p in latent_vars for p in predictors.keys()):
                y_val = np.zeros(N)
                for p_var, level in predictors.items():
                    # Dịch từ khóa UI sang dải trọng số toán học ngầm
                    if level == "Chủ chốt (Top 1)": base_beta = random.uniform(0.40, 0.50)
                    elif level == "Mạnh": base_beta = random.uniform(0.25, 0.35)
                    elif level == "Vừa": base_beta = random.uniform(0.15, 0.20)
                    elif level == "Yếu": base_beta = random.uniform(0.08, 0.12)
                    else: base_beta = random.uniform(-0.02, 0.02) # Loại (Sig > 0.05)
                    
                    # Nhân hệ số bù trừ hao hụt khi chia trung bình Likert
                    boosted_beta = base_beta * 1.6 
                    y_val += boosted_beta * latent_vars[p_var]
                
                # Biến Y được cộng thêm nhiễu nhẹ
                latent_vars[dep_var] = y_val + np.random.normal(0, 0.15, N)
                del paths_to_resolve[dep_var]
                resolved_this_round = True
        if not resolved_this_round: break

    raw_data = {}
    for construct, num_items in construct_items.items():
        if construct in latent_vars:
            target_a = alpha_targets.get(construct, 0.85)
            if target_a >= 0.99: target_a = 0.99
            var_e = num_items * 1.0 * ((1.0 / target_a) - 1.0)
            noise_std = np.sqrt(max(0.01, var_e)) 
            for i in range(1, num_items + 1):
                raw_data[f"{construct}{i}"] = latent_vars[construct] + np.random.normal(0, noise_std, N)
    return pd.DataFrame(raw_data)

def apply_ttest_anova_bias(df_combined, bias_config, dep_var):
    for demo_var, conditions in bias_config.items():
        for condition, score_shift in conditions.items():
            if demo_var in df_combined.columns:
                mask = df_combined[demo_var] == condition
                dep_cols = [col for col in df_combined.columns if col.startswith(dep_var)]
                for col in dep_cols: df_combined.loc[mask, col] += score_shift
    return df_combined

def convert_to_likert(df_continuous, mean_target, std_target):
    df_likert = pd.DataFrame()
    for col in df_continuous.columns:
        standardized = (df_continuous[col] - df_continuous[col].mean()) / df_continuous[col].std()
        shifted = standardized * std_target + mean_target
        df_likert[col] = np.clip(np.round(shifted), 1, 5).astype(int)
    return df_likert