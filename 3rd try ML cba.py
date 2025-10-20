# cement_optimizer_gui_with_targets.py
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import pickle
import matplotlib.pyplot as plt
import os, json, warnings
warnings.filterwarnings("ignore")

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext
import threading
import tempfile
import re

def safe_float_convert(value, default=0.0):
    """Safely convert a value to float, returning default if conversion fails"""
    try:
        # If it's already numeric (np, int, float, np.nan), try direct float conversion
        if value is None:
            return default
        # handle numpy types
        if isinstance(value, (int, float, np.floating, np.integer)):
            # NaN check
            if pd.isna(value):
                return default
            return float(value)
        s = str(value)
        # remove common noise: commas, parentheses, non-breaking spaces, percent sign, currency symbols
        s = s.replace(',', '').replace('(', '-').replace(')', '').replace('\xa0', '').strip()
        s = s.rstrip('%').strip()
        if s == '' or s.lower() in ('nan', 'none', 'n/a', '-'):
            return default
        return float(s)
    except (ValueError, TypeError):
        return default

# -----------------------------
# Helper math functions
# -----------------------------
def compute_LSF(ox):
    CaO, SiO2, Al2O3, Fe2O3 = ox[0], ox[1], ox[2], ox[3]
    denom = 2.8*SiO2 + 1.2*Al2O3 + 0.65*Fe2O3
    if denom == 0: return np.nan
    return CaO / denom * 100.0

def compute_SM(ox):
    SiO2, Al2O3, Fe2O3 = ox[1], ox[2], ox[3]
    denom = (Al2O3 + Fe2O3)
    if denom == 0: return np.nan
    return SiO2 / denom

def compute_AM(ox):
    Al2O3, Fe2O3 = ox[2], ox[3]
    if Fe2O3 == 0: return np.nan
    return Al2O3 / Fe2O3

# Constant feeder chemistry (order: CaO, SiO2, Al2O3, Fe2O3, MgO, SO3, K2O, Na2O, CL)
LS_const = np.array([52.50, 1.5, 0.22, 0.1, 1.0, 0.07, 0.03, 0.09, 0.09], dtype=float)
Sand_const = np.array([2.20, 87.0, 1.90, 1.0, 0.21, 0.04, 0.23, 0.26, 0.076], dtype=float)
Iron_const = np.array([1.75, 5.81, 2.90, 50.0, 1.01, 1.24, 1.46, 0.0, 0.5], dtype=float)

# -----------------------------
# GUI class
# -----------------------------
class CementOptimizerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Cement Raw Mill Optimizer (ML + Optimizer)")
        self.root.geometry("1200x820")
        self.rm_file_path = tk.StringVar()
        self.cba_file_path = tk.StringVar()
        self.models = []            # list of 4 models: mix, ls, sand, iron
        self.feature_cols = []      # features used by models (from CBA)
        self.predict_func = None
        self.create_widgets()

    def create_widgets(self):
        # top frames
        top = ttk.Frame(self.root, padding=8); top.grid(row=0, column=0, sticky="ew")
        files = ttk.LabelFrame(top, text="Files", padding=8); files.grid(row=0, column=0, sticky="ew")
        train = ttk.LabelFrame(top, text="Train", padding=8); train.grid(row=0, column=1, sticky="ew", padx=8)
        predict = ttk.LabelFrame(top, text="Predict / Optimize", padding=8); predict.grid(row=0, column=2, sticky="ew")

        # File selectors
        ttk.Label(files, text="Raw Mill file:").grid(row=0,column=0, sticky="w")
        ttk.Entry(files, textvariable=self.rm_file_path, width=48).grid(row=0,column=1, padx=4)
        ttk.Button(files, text="Browse", command=self.browse_rm_file).grid(row=0,column=2, padx=4)

        ttk.Label(files, text="CBA file:").grid(row=1,column=0, sticky="w")
        ttk.Entry(files, textvariable=self.cba_file_path, width=48).grid(row=1,column=1, padx=4)
        ttk.Button(files, text="Browse", command=self.browse_cba_file).grid(row=1,column=2, padx=4)

        # Train button & status
        self.train_status = tk.StringVar(value="Ready")
        ttk.Button(train, text="Train ML (labels from optimizer)", command=self.start_training).grid(row=0,column=0,padx=4,pady=4)
        ttk.Label(train, textvariable=self.train_status).grid(row=0,column=1,padx=4)

        # Predict inputs: CBA fields (user will type new pile chemistry)
        cba_frame = ttk.LabelFrame(self.root, text="New Pile (CBA) & Targets", padding=8)
        cba_frame.grid(row=1, column=0, sticky="ew", padx=8, pady=8)

        # CBA input fields
        self.cba_inputs = {}
        labels = ['CaO','SiO2','Al2O3','Fe2O3','MgO','SO3','K2O','Na2O','CL']
        default = {'CaO':40.0,'SiO2':20.0,'Al2O3':3.0,'Fe2O3':3.0,'MgO':1.0,'SO3':0.3,'K2O':0.2,'Na2O':0.05,'CL':0.01}
        for i, ox in enumerate(labels):
            ttk.Label(cba_frame, text=f"{ox}:").grid(row=i//3, column=(i%3)*2, sticky="e", padx=2, pady=2)
            var = tk.DoubleVar(value=default.get(ox, 0.0))
            ttk.Entry(cba_frame, textvariable=var, width=10).grid(row=i//3, column=(i%3)*2+1, padx=4, pady=2)
            self.cba_inputs[ox] = var

        # Targets inputs
        ttk.Label(cba_frame, text="Target LSF:").grid(row=4, column=6, sticky="e")
        self.target_lsf = tk.DoubleVar(value=98.5)
        ttk.Entry(cba_frame, textvariable=self.target_lsf, width=8).grid(row=4, column=7, padx=4)

        ttk.Label(cba_frame, text="Target SM:").grid(row=5, column=6, sticky="e")
        self.target_sm = tk.DoubleVar(value=2.4)
        ttk.Entry(cba_frame, textvariable=self.target_sm, width=8).grid(row=5, column=7, padx=4)

        ttk.Label(cba_frame, text="Target AM:").grid(row=6, column=6, sticky="e")
        self.target_am = tk.DoubleVar(value=1.5)
        ttk.Entry(cba_frame, textvariable=self.target_am, width=8).grid(row=6, column=7, padx=4)

        # Predict & Optimize buttons
        btn_frame = ttk.Frame(cba_frame)
        btn_frame.grid(row=7, column=0, columnspan=9, pady=8)
        ttk.Button(btn_frame, text="Predict (ML)", command=self.predict_setpoints_ml).grid(row=0, column=0, padx=6)
        ttk.Button(btn_frame, text="Optimize to Targets (QP)", command=self.optimize_to_targets).grid(row=0, column=1, padx=6)
        ttk.Button(btn_frame, text="Save Models", command=self.save_models).grid(row=0, column=2, padx=6)
        ttk.Button(btn_frame, text="Load Models", command=self.load_models).grid(row=0, column=3, padx=6)

        # Results area
        results_frame = ttk.LabelFrame(self.root, text="Results & Log", padding=8)
        results_frame.grid(row=2, column=0, sticky="nsew", padx=8, pady=8)
        self.root.rowconfigure(2, weight=1)
        self.results_text = scrolledtext.ScrolledText(results_frame, height=18)
        self.results_text.pack(fill="both", expand=True)

        # Short status strip
        self.statusbar = tk.StringVar(value="Idle")
        ttk.Label(self.root, textvariable=self.statusbar).grid(row=3, column=0, sticky="ew")

    # -------------------------
    # File dialogs
    # -------------------------
    def browse_rm_file(self):
        fn = filedialog.askopenfilename(title="Select raw mill file", filetypes=[("Excel","*.xlsx;*.xls"),("All","*.*")])
        if fn: self.rm_file_path.set(fn)

    def browse_cba_file(self):
        fn = filedialog.askopenfilename(title="Select CBA file", filetypes=[("Excel","*.xlsx;*.xls"),("All","*.*")])
        if fn: self.cba_file_path.set(fn)

    # -------------------------
    # Training pipeline
    # -------------------------
    def start_training(self):
        threading.Thread(target=self.run_training, daemon=True).start()

    def run_training(self):
        try:
            self.train_status.set("Training...")
            self.statusbar.set("Loading files...")
            self.results_text.insert(tk.END, "Loading files...\n"); self.results_text.see(tk.END)

            rm_path = self.rm_file_path.get(); cba_path = self.cba_file_path.get()
            if not rm_path or not cba_path:
                messagebox.showerror("Error","Select both files before training"); self.train_status.set("Ready"); return

            rm = pd.read_excel(rm_path, engine='openpyxl')
            cba = pd.read_excel(cba_path, engine='openpyxl')
            rm.columns = rm.columns.map(str).str.strip(); cba.columns = cba.columns.map(str).str.strip()

            # --- Coerce CBA columns to numeric where possible (keep pile column as string) ---
            # detect pile column name first (we need it as str)
            pile_rm = next((c for c in rm.columns if "pile" in c.lower()), None)
            pile_cba = next((c for c in cba.columns if "pile" in c.lower()), None)
            # perform numeric coercion on cba columns except pile identifier
            if pile_cba:
                for col in cba.columns:
                    if col == pile_cba:
                        # Keep pile id as string
                        cba[col] = cba[col].astype(str)
                    else:
                        # remove common formatting and coerce
                        cba[col] = pd.to_numeric(
                            cba[col].astype(str)
                                .str.replace(',', '', regex=False)
                                .str.replace('\xa0', '', regex=False)
                                .str.replace('(', '-', regex=False)
                                .str.replace(')', '', regex=False)
                                .str.rstrip('%')
                                .str.strip(),
                            errors='coerce'
                        )
            else:
                # If no pile column yet, still try to coerce all columns
                for col in cba.columns:
                    cba[col] = pd.to_numeric(
                        cba[col].astype(str)
                            .str.replace(',', '', regex=False)
                            .str.replace('\xa0', '', regex=False)
                            .str.replace('(', '-', regex=False)
                            .str.replace(')', '', regex=False)
                            .str.rstrip('%')
                            .str.strip(),
                        errors='coerce'
                    )
            self.results_text.insert(tk.END, f"Coerced CBA columns to numeric where possible.\n"); self.results_text.see(tk.END)

            # find pile columns
            pile_rm = next((c for c in rm.columns if "pile" in c.lower()), None)
            pile_cba = next((c for c in cba.columns if "pile" in c.lower()), None)
            if pile_rm is None or pile_cba is None:
                messagebox.showerror("Error","Could not find 'pile' column in files"); self.train_status.set("Ready"); return

            rm[pile_rm] = rm[pile_rm].astype(str); cba[pile_cba] = cba[pile_cba].astype(str)
            df = rm.merge(cba, how="left", left_on=pile_rm, right_on=pile_cba)
            self.results_text.insert(tk.END, f"Merged rows: {len(df)}\n"); self.results_text.see(tk.END)

            # find feeder columns (fallback logic)
            def find(dfcols, keys):
                cols = list(dfcols)

                # 1) exact case-insensitive match
                for k in keys:
                    for c in cols:
                        if k.lower() == c.lower():
                            return c

                # 2) whole-word match for multi-char keys (use word boundaries)
                for k in keys:
                    if len(k) == 1:
                        continue
                    pattern = re.compile(r'\b' + re.escape(k.lower()) + r'\b')
                    for c in cols:
                        if pattern.search(c.lower()):
                            return c

                # 3) substring match for multi-char keys (fallback)
                for k in keys:
                    if len(k) == 1:
                        continue
                    for c in cols:
                        if k.lower() in c.lower():
                            return c

                # 4) single-letter keys: only allow exact-equality (no substring)
                for k in keys:
                    if len(k) == 1:
                        for c in cols:
                            if c.strip().lower() == k.lower():
                                return c

                return None

            mix_col = find(df.columns, ["U","mix","MIX%","mix_%","mix feeder"])
            ls_col = find(df.columns, ["V","LS%","limestone"])
            sand_col = find(df.columns, ["W", "SAND%","sand"])
            iron_col = find(df.columns, ["X","IRON%"])
            if not all([mix_col, ls_col, sand_col, iron_col]):
                # fallback to first 4 numeric columns after pile column
                cols = list(df.columns)
                pidx = cols.index(pile_rm)
                numeric_after = [c for c in cols[pidx+1:pidx+20] if pd.api.types.is_numeric_dtype(df[c])]
                if len(numeric_after) >= 4:
                    mix_col, ls_col, sand_col, iron_col = numeric_after[:4]
            self.results_text.insert(tk.END, f"Detected feeders: mix={mix_col}, ls={ls_col}, sand={sand_col}, iron={iron_col}\n")

            # per-pile optimization -> labels
            piles = df[pile_rm].dropna().unique().tolist()
            pile_results = []
            weights = [1.0, 1.0, 1.0]  # equal weights for LSF, SM, AM

            # map CBA column names heuristically
            cba_col_map = {
                'CaO': ['cao','cao cba','cao  cba','cao cba','caO'],
                'SiO2': ['sio2','sio2 cba','si02','si02 cba'],
                'Al2O3': ['al2o3','al2o3 cba'],
                'Fe2O3': ['fe2o3','fe2o3 cba'],
                'MgO': ['mgo','mgo cba'],
                'SO3': ['so3','so3 cba'],
                'K2O': ['k2o','k2o cba'],
                'Na2O': ['na2o','na2o cba'],
                'CL': ['cl','cl cba']
            }

            def find_cba_col(cba_cols, names):
                for n in names:
                    for c in cba_cols:
                        if n in c.lower(): return c
                return None

            # build pile_labels
            for pile in piles:
                rows = df[df[pile_rm] == pile]
                if rows.empty: continue
                cba_row = cba[cba[pile_cba] == pile]
                if cba_row.empty: continue
                cba_row = cba_row.iloc[0]

                # build mix_vec in order [CaO, SiO2, Al2O3, Fe2O3, MgO, SO3, K2O, Na2O, CL]
                mix_vec = []
                for key in ['CaO','SiO2','Al2O3','Fe2O3','MgO','SO3','K2O','Na2O','CL']:
                    colname = find_cba_col(list(cba.columns), cba_col_map[key])
                    val = safe_float_convert(cba_row[colname]) if colname is not None and pd.notna(cba_row[colname]) else np.nan
                    mix_vec.append(val)
                mix_vec = np.array(mix_vec, dtype=float)
                if np.any(np.isnan(mix_vec)):
                    continue

                # detect targets median for this pile (heuristic)
                # look for target-containing column names
                def find_target(colset, keywords):
                    for c in colset:
                        cl = c.lower()
                        if any(k in cl for k in keywords) and 'target' in cl:
                            return c
                    return None

                lsf_col = find_target(list(df.columns), ['lsf'])
                sm_col = find_target(list(df.columns), ['sim','sm'])
                am_col = find_target(list(df.columns), ['alm','am'])
                # fallback to common names
                if lsf_col is None:
                    lsf_col = next((c for c in df.columns if 'lsf' == c.lower()), None)
                if sm_col is None:
                    sm_col = next((c for c in df.columns if c.lower() in ('sm','sim')), None)
                if am_col is None:
                    am_col = next((c for c in df.columns if c.lower() in ('am','alm')), None)
                if not (lsf_col and sm_col and am_col):
                    # try any column containing 'target' and pick first 3 if available
                    targ_candidates = [c for c in df.columns if 'target' in c.lower()]
                    if len(targ_candidates) >= 3:
                        lsf_col, sm_col, am_col = targ_candidates[:3]
                if not (lsf_col and sm_col and am_col):
                    continue

                # get numeric medians robustly
                target_lsf = float(pd.to_numeric(rows[lsf_col], errors='coerce').median()) if lsf_col in rows.columns else 0.0
                target_sm  = float(pd.to_numeric(rows[sm_col], errors='coerce').median())  if sm_col in rows.columns else 0.0
                target_am  = float(pd.to_numeric(rows[am_col], errors='coerce').median())  if am_col in rows.columns else 0.0

                # initial feeders (from historical average if available)
                init = []
                for col in [mix_col, ls_col, sand_col, iron_col]:
                    if col in rows.columns:
                        med = pd.to_numeric(rows[col], errors='coerce').median()
                        val = safe_float_convert(med, 0.25)
                        if pd.isna(val): val = 0.25
                    else:
                        val = 0.25
                    init.append(val)
                x0 = np.array(init, dtype=float)
                if x0.sum() <= 0: x0 = np.array([0.4,0.3,0.2,0.1])
                x0 = x0 / x0.sum()

                # local objective for this pile
                def local_obj(f):
                    S = np.column_stack([mix_vec, LS_const, Sand_const, Iron_const])
                    ox = S.dot(f)
                    lsf = compute_LSF(ox); sm = compute_SM(ox); am = compute_AM(ox)
                    err = 0.0
                    if not np.isnan(lsf): err += (lsf - target_lsf)**2
                    else: err += 1e3
                    if not np.isnan(sm): err += (sm - target_sm)**2
                    else: err += 1e3
                    if not np.isnan(am): err += (am - target_am)**2
                    else: err += 1e3
                    err += 0.01 * np.sum((f-0.25)**2)
                    return err

                bounds = [(0.02, 0.9)]*4
                cons = ({'type':'eq','fun': lambda x: np.sum(x)-1.0},)
                res = minimize(local_obj, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter':200})
                if res.success:
                    f_opt = res.x / res.x.sum()
                else:
                    f_opt = x0 / x0.sum()

                S = np.column_stack([mix_vec, LS_const, Sand_const, Iron_const])
                achieved_ox = S.dot(f_opt)
                achieved = {"LSF": compute_LSF(achieved_ox), "SM": compute_SM(achieved_ox), "AM": compute_AM(achieved_ox)}

                pile_results.append({
                    "pile": str(pile),
                    "mix_pct_opt": float(f_opt[0]),
                    "ls_pct_opt": float(f_opt[1]),
                    "sand_pct_opt": float(f_opt[2]),
                    "iron_pct_opt": float(f_opt[3]),
                    "achieved_LSF": achieved["LSF"],
                    "achieved_SM": achieved["SM"],
                    "achieved_AM": achieved["AM"],
                    "target_LSF": float(target_lsf),
                    "target_SM": float(target_sm),
                    "target_AM": float(target_am)
                })

            if not pile_results:
                messagebox.showerror("Error","No pile labels generated. Check CBA/pile names.")
                self.train_status.set("Ready"); self.statusbar.set("Ready"); return

            pile_df = pd.DataFrame(pile_results)
            # merge with CBA to get feature columns
            cba_clean = cba.copy(); cba_clean.columns = cba_clean.columns.str.strip()
            cba_clean[pile_cba] = cba_clean[pile_cba].astype(str); cba_clean = cba_clean.rename(columns={pile_cba:"pile"})
            train_df = pile_df.merge(cba_clean, on="pile", how="left")
            # feature cols = numeric CBA columns except 'pile'
            self.feature_cols = [c for c in cba_clean.columns if c != "pile" and pd.api.types.is_numeric_dtype(cba_clean[c])]
            if not self.feature_cols:
                messagebox.showerror("Error","No numeric CBA feature columns found.")
                self.train_status.set("Ready"); self.statusbar.set("Ready"); return

            # ensure CBA feature columns are numeric in train_df
            if "pile" in cba_clean.columns:
                feature_candidates = [c for c in cba_clean.columns if c != "pile"]
            else:
                feature_candidates = list(cba_clean.columns)

            # coerce train_df feature columns to numeric and pick numeric ones
            for col in feature_candidates:
                train_df[col] = pd.to_numeric(train_df[col], errors='coerce')

            self.feature_cols = [c for c in feature_candidates if c in train_df.columns and pd.api.types.is_numeric_dtype(train_df[c])]

            if not self.feature_cols:
                messagebox.showerror("Error","No numeric CBA feature columns found.")
                self.train_status.set("Ready"); self.statusbar.set("Ready"); return

            # Prepare X (numeric) and Y
            train_df[self.feature_cols] = train_df[self.feature_cols].fillna(0.0)
            X = train_df[self.feature_cols].values
            Y = train_df[["mix_pct_opt","ls_pct_opt","sand_pct_opt","iron_pct_opt"]].values

            # train one LightGBM per output
            self.models = []
            preds_cv = np.zeros_like(Y)
            kf = KFold(n_splits=min(3, max(2, len(train_df))), shuffle=True, random_state=42)
            # use LGBMRegressor API (supports eval_set + early_stopping_rounds cleanly)
            for j in range(Y.shape[1]):
                yj = Y[:, j]
                preds_j = np.zeros(len(yj))
                last_model = None
                for train_idx, val_idx in kf.split(X):
                    X_tr, y_tr = X[train_idx], yj[train_idx]
                    X_val, y_val = X[val_idx], yj[val_idx]
                    model = lgb.LGBMRegressor(objective='regression',
                                          learning_rate=0.05,
                                          num_leaves=15,
                                          n_estimators=200,
                                          random_state=42)
                    # fit with eval_set using callback-based early stopping (works with newer LightGBM)
                    cbs = [lgb.early_stopping(stopping_rounds=20), lgb.log_evaluation(period=0)]
                    model.fit(X_tr, y_tr,
                              eval_set=[(X_val, y_val)],
                              eval_metric='rmse',
                              callbacks=cbs)
                    preds_j[val_idx] = model.predict(X_val)
                    last_model = model
                # final model on full data; use last_model.best_iteration_ if available
                est = max(50, int(getattr(last_model, 'best_iteration_', 100) * 1.1))
                final_model = lgb.LGBMRegressor(objective='regression',
                                                learning_rate=0.05,
                                                num_leaves=15,
                                                n_estimators=est,
                                                random_state=42)
                # 'verbose' is not a valid kwarg for LGBMRegressor.fit() in some versions — remove it
                final_model.fit(X, yj)
                self.models.append(final_model)
                preds_cv[:, j] = preds_j

            rmse = np.sqrt(mean_squared_error(Y, preds_cv))
            # save models temporarily
            tmp = Path(tempfile.gettempdir())/"cement_optimizer_models"
            tmp.mkdir(exist_ok=True)
            with open(tmp/"models.pkl","wb") as f:
                pickle.dump({"models":self.models, "feature_cols":self.feature_cols}, f)

            self.train_status.set(f"Trained {len(self.models)} models. RMSE: {rmse:.4f}")
            self.results_text.insert(tk.END, f"Training finished. Samples: {len(train_df)}, RMSE: {rmse:.4f}\n")
            self.results_text.insert(tk.END, f"Feature columns: {self.feature_cols}\n\n"); self.results_text.see(tk.END)
            self.statusbar.set("Training completed")
            self.create_prediction_function()
        except Exception as e:
            import traceback
            self.results_text.insert(tk.END, f"Training error:\n{traceback.format_exc()}\n"); self.results_text.see(tk.END)
            messagebox.showerror("Error", f"Training failed: {e}")
            self.train_status.set("Ready")
            self.statusbar.set("Error")

    # -------------------------
    # Save / load models
    # -------------------------
    def save_models(self):
        if not self.models:
            messagebox.showerror("Error","No trained models to save")
            return
        fn = filedialog.asksaveasfilename(defaultextension=".pkl", filetypes=[("Pickle","*.pkl")])
        if not fn: return
        with open(fn,"wb") as f:
            pickle.dump({"models":self.models,"feature_cols":self.feature_cols}, f)
        messagebox.showinfo("Saved", f"Models saved to {fn}")

    def load_models(self):
        fn = filedialog.askopenfilename(title="Load models (.pkl)", filetypes=[("Pickle","*.pkl")])
        if not fn: return
        with open(fn,"rb") as f:
            d = pickle.load(f)
        self.models = d.get("models",[])
        self.feature_cols = d.get("feature_cols",[])
        messagebox.showinfo("Loaded", f"Loaded {len(self.models)} models, feature_cols: {len(self.feature_cols)}")
        self.create_prediction_function()

    # -------------------------
    # Build prediction function
    # -------------------------
    def create_prediction_function(self):
        if not self.models or len(self.models) < 4:
            self.predict_func = None
            return

        def predict_new_pile(cba_dict):
            # Build a row with feature_cols using cba_dict values (map names heuristically)
            row = {}
            # mapping simple: match substrings
            for feat in self.feature_cols:
                f = feat.lower()
                if 'cao' in f or 'ca'==f.strip().lower():
                    row[feat] = cba_dict.get('CaO', 0.0)
                elif 'si' in f:
                    row[feat] = cba_dict.get('SiO2', 0.0)
                elif 'al' in f:
                    row[feat] = cba_dict.get('Al2O3', 0.0)
                elif 'fe' in f and 'fe2' in f or 'fe2o3' in f or 'fe2' in f:
                    row[feat] = cba_dict.get('Fe2O3', 0.0)
                elif 'fe' in f:
                    # if feature name has 'fe' but not fe2o3 substring, still use Fe2O3 as best guess
                    row[feat] = cba_dict.get('Fe2O3', 0.0)
                elif 'mgo' in f or 'mg' in f:
                    row[feat] = cba_dict.get('MgO', 0.0)
                elif 'so3' in f or 'so' in f:
                    row[feat] = cba_dict.get('SO3', 0.0)
                elif 'k2o' in f or 'k2' in f or 'k' in f:
                    row[feat] = cba_dict.get('K2O', 0.0)
                elif 'na2o' in f or 'na' in f:
                    row[feat] = cba_dict.get('Na2O', 0.0)
                elif 'cl' in f:
                    row[feat] = cba_dict.get('CL', 0.0)
                else:
                    # default to 0 if unknown
                    row[feat] = cba_dict.get(feat, 0.0)
            # Build X_new
            X_new = pd.DataFrame([row])[self.feature_cols].fillna(0.0).values
            preds = []
            # Use first 4 models in order (mix, ls, sand, iron) as stored
            for i in range(4):
                pred = float(self.models[i].predict(X_new)[0])
                preds.append(np.clip(pred, 0.02, 0.9))
            preds = np.array(preds)
            preds = preds / preds.sum()
            return {"mix_pct": preds[0], "ls_pct": preds[1], "sand_pct": preds[2], "iron_pct": preds[3]}

        self.predict_func = predict_new_pile

    # -------------------------
    # ML prediction button
    # -------------------------
    def predict_setpoints_ml(self):
        if not self.predict_func:
            messagebox.showerror("Error","No trained models available. Train or load models first.")
            return
        # build cba dict from GUI
        cba_dict = {k: float(v.get()) for k,v in self.cba_inputs.items()}
        result = self.predict_func(cba_dict)
        # compute achieved oxides and indices
        mix_vec = np.array([cba_dict.get('CaO',0.0), cba_dict.get('SiO2',0.0), cba_dict.get('Al2O3',0.0),
                            cba_dict.get('Fe2O3',0.0), cba_dict.get('MgO',0.0), cba_dict.get('SO3',0.0),
                            cba_dict.get('K2O',0.0), cba_dict.get('Na2O',0.0), cba_dict.get('CL',0.0)], dtype=float)
        f = np.array([result['mix_pct'], result['ls_pct'], result['sand_pct'], result['iron_pct']])
        S = np.column_stack([mix_vec, LS_const, Sand_const, Iron_const])
        achieved_ox = S.dot(f)
        achieved_lsf = compute_LSF(achieved_ox); achieved_sm = compute_SM(achieved_ox); achieved_am = compute_AM(achieved_ox)

        # targets from GUI
        targ_lsf = float(self.target_lsf.get()); targ_sm = float(self.target_sm.get()); targ_am = float(self.target_am.get())

        out = "\n=== ML Prediction ===\n"
        out += f"Predicted feeders (ML):\n  Mix: {result['mix_pct']:.3%}\n  LS: {result['ls_pct']:.3%}\n  Sand: {result['sand_pct']:.3%}\n  Iron: {result['iron_pct']:.3%}\n"
        out += f"Predicted indices after applying ML feeders:\n  LSF = {achieved_lsf:.3f} (target {targ_lsf})  delta = {achieved_lsf - targ_lsf:+.3f}\n"
        out += f"  SM  = {achieved_sm:.3f} (target {targ_sm})  delta = {achieved_sm - targ_sm:+.3f}\n"
        out += f"  AM  = {achieved_am:.3f} (target {targ_am})  delta = {achieved_am - targ_am:+.3f}\n\n"

        self.results_text.insert(tk.END, out); self.results_text.see(tk.END)
        self.pred_results = out
        messagebox.showinfo("ML Prediction", out)

    # -------------------------
    # Optimizer button: SLSQP to match targets
    # -------------------------
    def optimize_to_targets(self):
        # build mix_vec and targets
        cba_dict = {k: float(v.get()) for k,v in self.cba_inputs.items()}
        mix_vec = np.array([cba_dict.get('CaO',0.0), cba_dict.get('SiO2',0.0), cba_dict.get('Al2O3',0.0),
                            cba_dict.get('Fe2O3',0.0), cba_dict.get('MgO',0.0), cba_dict.get('SO3',0.0),
                            cba_dict.get('K2O',0.0), cba_dict.get('Na2O',0.0), cba_dict.get('CL',0.0)], dtype=float)
        targ = np.array([float(self.target_lsf.get()), float(self.target_sm.get()), float(self.target_am.get())], dtype=float)

        # objective: squared violation of targets (no tolerance here; could add tolerance)
        def obj(f):
            S = np.column_stack([mix_vec, LS_const, Sand_const, Iron_const])
            ox = S.dot(f)
            lsf = compute_LSF(ox); sm = compute_SM(ox); am = compute_AM(ox)
            # if NaN, penalize heavily
            err = 0.0
            err += (lsf - targ[0])**2 if not np.isnan(lsf) else 1e6
            err += (sm - targ[1])**2 if not np.isnan(sm) else 1e6
            err += (am - targ[2])**2 if not np.isnan(am) else 1e6
            err += 0.01*np.sum((f-0.25)**2)
            return err

        # initial guess: try ML prediction if available, else equal split
        if self.predict_func:
            ml_guess = self.predict_func(cba_dict)
            x0 = np.array([ml_guess['mix_pct'], ml_guess['ls_pct'], ml_guess['sand_pct'], ml_guess['iron_pct']], dtype=float)
        else:
            x0 = np.array([0.5,0.3,0.15,0.05], dtype=float)
        x0 = np.clip(x0, 0.02, 0.9)
        x0 = x0 / x0.sum()

        bounds = [(0.02, 0.9)]*4
        cons = ({'type':'eq', 'fun': lambda x: np.sum(x)-1.0},)
        res = minimize(obj, x0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter':500})
        if not res.success:
            messagebox.showwarning("Optimizer", "Optimizer did not converge; returning best attempt.")
        f_opt = np.clip(res.x, 0.02, 0.98)
        f_opt = f_opt / f_opt.sum()

        S = np.column_stack([mix_vec, LS_const, Sand_const, Iron_const])
        ox = S.dot(f_opt)
        achieved_lsf = compute_LSF(ox); achieved_sm = compute_SM(ox); achieved_am = compute_AM(ox)

        out = "\n=== Optimizer Result ===\n"
        out += f"Optimized feeders:\n  Mix: {f_opt[0]:.3%}\n  LS: {f_opt[1]:.3%}\n  Sand: {f_opt[2]:.3%}\n  Iron: {f_opt[3]:.3%}\n"
        out += f"Achieved indices:\n  LSF = {achieved_lsf:.3f} (target {targ[0]})  delta = {achieved_lsf - targ[0]:+.3f}\n"
        out += f"  SM  = {achieved_sm:.3f} (target {targ[1]})  delta = {achieved_sm - targ[1]:+.3f}\n"
        out += f"  AM  = {achieved_am:.3f} (target {targ[2]})  delta = {achieved_am - targ[2]:+.3f}\n\n"

        self.results_text.insert(tk.END, out); self.results_text.see(tk.END)
        messagebox.showinfo("Optimizer Result", out)

# -----------------------------
# Run app
# -----------------------------
def main():
    root = tk.Tk()
    app = CementOptimizerGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
